import pandas as pd
import pytest

from rat_pose import report
from rat_pose.metrics import match_rate_at_wrong
from rat_pose.report import (
    common_points,
    from_tensorflow,
    score_run,
    scoring_images,
    summarize_run,
)


def image_table():
    return pd.DataFrame(
        {
            "image_id": list("abcde"),
            "animal": ["r1", "r1", "r2", "r3", "r3"],
            "split": ["val", "val", "test_new_animal", "train", "excluded"],
            "all_videos": [["v1"], ["v2", "v9"], ["v3"], ["v4"], ["v5"]],
        }
    )


def test_adaptation_videos_and_training_animals_are_left_out():
    images = image_table()
    assert scoring_images(images, {}, set()).image_id.tolist() == ["a", "b", "c"]
    # v9 is a second name of the video of frame b
    kept = scoring_images(images, {"r1": ["v9"]}, set())
    assert kept.image_id.tolist() == ["a", "c"]
    assert scoring_images(images, {}, {"r1"}).image_id.tolist() == ["c"]


def test_tensorflow_names_become_ours():
    raw = pd.DataFrame(
        {
            "image_id": ["a"] * 3,
            "source_keypoint": ["redLED_C", "hood base", "driveFront"],
            "x": [1.0, 2.0, 3.0],
            "y": [1.0, 2.0, 3.0],
            "confidence": [0.9, 0.8, 0.7],
        }
    )
    table = from_tensorflow(raw, "")
    assert table.keypoint.tolist() == ["redLED", "hoodBase"]
    with pytest.raises(ValueError, match="twice"):
        from_tensorflow(pd.concat([raw, raw]), "")


@pytest.fixture
def data(tmp_path):
    """Four held-out frames, each of another rat."""
    folder = tmp_path / "data"
    folder.mkdir()
    images = pd.DataFrame(
        {
            "image_id": ["v1", "v2", "t1", "t2"],
            "animal": ["r1", "rs45", "r2", "r3"],
            "environment": ["maze", "maze", "hexmaze", None],
            "video": ["a", "20250729_rs45_1", "c", "d"],
            "split": ["val", "val", "test_new_rig", "test_new_animal"],
            "width": 800,
            "height": 600,
        }
    )
    images.assign(all_videos=[[v] for v in images.video]).to_parquet(
        folder / "images.parquet"
    )
    points = [
        (i, name, x, 300.0, "placed")
        for i in images.image_id
        for name, x in (("greenLED", 400.0), ("tailBase", 300.0), ("hindJointL", 320.0))
    ]
    columns = ["image_id", "keypoint", "x", "y", "state"]
    pd.DataFrame(points, columns=columns).to_parquet(folder / "points.parquet")
    pd.DataFrame(
        {"image_id": ["t1"], "source_project": ["/p/run-ab12-2025-01-01"]}
    ).to_parquet(folder / "sources.parquet")
    return folder


def test_a_lab_model_is_scored_on_rats_it_has_not_seen(data, tmp_path, monkeypatch):
    monkeypatch.setattr(
        report, "load_adaptation_videos", lambda: {"rs45": ["20250729_rs45_1"]}
    )
    run = tmp_path / "lab"
    run.mkdir()
    (run / "source.txt").write_text("/p/run-ab12-2025-01-01\n")
    rows = [
        (i, name, x, 300.0, 0.9)
        for i in ("v1", "v2", "t1", "t2")
        for name, x in (("greenLED", 400.0), ("hindlimbL", 320.0))
    ]
    columns = ["image_id", "source_keypoint", "x", "y", "confidence"]
    pd.DataFrame(rows, columns=columns).to_csv(run / "raw.csv", index=False)
    scored = score_run(run, data)
    # not rs45, whose video supplies adaptation frames, nor r2, which it trained on
    assert dict(zip(scored.animal, scored.split, strict=True)) == {
        "r1": "val",
        "r3": "test_new_animal",
    }
    # hindlimb is the hip in this labeller's projects
    assert set(scored.keypoint) == {"greenLED", "hindJointL"}
    assert (scored.error == 0).all()
    summary = summarize_run(scored)
    assert summary.points.sum() == len(scored)  # r3 has no known environment


def test_a_new_model_is_scored_on_every_held_out_split(data, tmp_path):
    run = tmp_path / "ours"
    run.mkdir()
    points = pd.read_parquet(data / "points.parquet")
    points.assign(x=points.x + 20, confidence=0.9).to_parquet(
        run / "predictions.parquet"
    )
    scored = score_run(run, data)
    assert "test_new_rig" in set(scored.split)
    images = pd.read_parquet(data / "images.parquet").head(1)
    assert set(score_run(run, data, images).image_id) == {"v1"}
    assert scored.error[scored.animal == "r1"].tolist() == pytest.approx([0.2] * 3)


def test_summary_columns():
    n = 100
    wrong = [False] * 97 + [True] * 3
    scored = pd.DataFrame(
        {
            "animal": "r1",
            "split": "val",
            "environment": "maze",
            "keypoint": "greenLED",
            "placed": True,
            "confidence": [0.99] * 50 + [0.9] * 47 + [0.8] * 3,
            "usable": [not w for w in wrong],
            "wrong": wrong,
        }
    )
    scored.loc[60, ["usable", "wrong"]] = False, True
    row = summarize_run(scored).iloc[0]
    assert (row.points, row.animals) == (n, 1)
    assert row.usable == pytest.approx(0.96)  # 1 wrong of 100 above 0.8
    assert row.usable_5 == pytest.approx(0.96)
    assert (row.usable_95, row.wrong_95) == (0.5, 0)
    strict = scored.assign(confidence=[0.9] * 50 + [0.8] * 50)
    row = summarize_run(strict).iloc[0]
    assert (row.usable, row.usable_5) == pytest.approx((0.5, 0.96))


def test_inventing_a_blank_led_counts_as_wrong(data, tmp_path):
    # one video that labels the red LED in three of its four frames
    images = pd.read_parquet(data / "images.parquet")
    images = images.assign(
        split="val", animal="r1", video="a", all_videos=[["a"]] * len(images)
    )
    images.to_parquet(data / "images.parquet")
    points = pd.read_parquet(data / "points.parquet")
    red = points[points.keypoint == "greenLED"].assign(keypoint="redLED")
    labelled = pd.concat([points, red[red.image_id != "t2"]])
    labelled.to_parquet(data / "points.parquet")
    pd.DataFrame(columns=["image_id", "keypoint"]).to_csv(
        data / "conflicts.csv", index=False
    )
    run = tmp_path / "ours"
    run.mkdir()
    pd.concat([points, red]).assign(confidence=0.9).to_parquet(
        run / "predictions.parquet"
    )
    assert not score_run(run, data).wrong.any()
    scored = score_run(run, data, hide_blanks=True)
    wrong = scored[scored.wrong]
    assert wrong[["image_id", "keypoint"]].values.tolist() == [["t2", "redLED"]]


def test_overall_score_skips_rare_points():
    common = pd.DataFrame(
        {
            "animal": "r1",
            "environment": "maze",
            "keypoint": "greenLED",
            "placed": True,
            "confidence": 0.9,
            "usable": [True] * 15 + [False] * 5,
            "wrong": False,
        }
    )
    rare = common.head(19).assign(keypoint="nose", usable=False)
    kept = common_points(pd.concat([common, rare]))
    assert set(kept.keypoint) == {"greenLED"}
    assert match_rate_at_wrong(kept).usable == pytest.approx(0.75)


def test_hidden_points_do_not_make_a_keypoint_common():
    scored = pd.DataFrame(
        {
            "animal": "r1",
            "environment": "maze",
            "keypoint": "redLED",
            "placed": [True] * 5 + [False] * 30,
        }
    )
    assert common_points(scored).empty
