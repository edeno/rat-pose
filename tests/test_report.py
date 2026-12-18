import pandas as pd
import pytest

from rat_pose import report
from rat_pose.metrics import match_rate_at_wrong
from rat_pose.report import (
    common_points,
    from_tensorflow,
    score_run,
    scoring_images,
    summarize_at,
    summarize_hard,
    summarize_run,
    with_checked_leds,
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
    assert table.keypoint.tolist() == ["redLED_C", "hoodBase"]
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
            "project_count": 1,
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
    pd.DataFrame({"image_id": [], "keypoint": []}).to_csv(
        folder / "conflicts.csv", index=False
    )
    return folder


def test_a_dataset_with_older_names_is_scored_on_every_point(data, tmp_path):
    points = pd.read_parquet(data / "points.parquet")
    red = points[points.keypoint == "greenLED"].assign(keypoint="redLED")
    points = pd.concat([points, red.assign(y=red.y + 20)])
    points.to_parquet(data / "points.parquet")
    run = tmp_path / "ours"
    run.mkdir()
    now = points.assign(keypoint=points.keypoint.replace("redLED", "redLED_C"))
    now.assign(confidence=0.9).to_parquet(run / "predictions.parquet")
    scored = score_run(run, data)
    assert (scored.keypoint == "redLED_C").sum() == 4


def test_blank_leds_in_our_own_frames_are_not_judged(data, tmp_path):
    images = pd.read_parquet(data / "images.parquet").assign(video="v")
    points = pd.read_parquet(data / "points.parquet")
    run = tmp_path / "ours"
    run.mkdir()
    points.assign(confidence=0.9).to_parquet(run / "predictions.parquet")
    blank = points.image_id.isin(["v1", "v2"]) & (points.keypoint == "greenLED")
    points[~blank].to_parquet(data / "points.parquet")
    ours = images.image_id == "v1"
    images["project_count"] = (~ours).astype(int)
    images.to_parquet(data / "images.parquet")
    scored = score_run(run, data, hide_blanks=True)
    leds = scored[scored.keypoint == "greenLED"].set_index("image_id").placed
    assert leds.to_dict() == {"v2": False, "t1": True, "t2": True}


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
    red = points[points.keypoint == "greenLED"].assign(keypoint="redLED_C")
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
    assert wrong[["image_id", "keypoint"]].values.tolist() == [["t2", "redLED_C"]]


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
            "keypoint": "redLED_C",
            "placed": [True] * 5 + [False] * 30,
        }
    )
    assert common_points(scored).empty


def test_predictions_saved_with_older_names_are_scored(data, tmp_path):
    run = tmp_path / "old"
    run.mkdir()
    points = pd.read_parquet(data / "points.parquet")
    points = pd.concat(
        [points, points[points.keypoint == "greenLED"].assign(keypoint="redLED_C")]
    )
    points.to_parquet(data / "points.parquet")
    old = points.assign(
        keypoint=points.keypoint.replace({"redLED_C": "redLED"}), confidence=0.9
    )
    old.to_parquet(run / "predictions.parquet")
    assert "redLED_C" in set(score_run(run, data).keypoint)


def test_checked_leds_replace_the_older_labels_of_hard_frames():
    points = pd.DataFrame(
        [
            ("h", "greenLED", 10.0, 10.0, "placed"),
            ("h", "redLED_C", 30.0, 10.0, "placed"),
            ("h", "tailBase", 50.0, 50.0, "placed"),
            ("u", "greenLED", 5.0, 5.0, "placed"),
            ("other", "greenLED", 1.0, 1.0, "placed"),
        ],
        columns=["image_id", "keypoint", "x", "y", "state"],
    )
    checked = pd.DataFrame(
        [
            ("h", "greenLED", "placed", 12.0, 11.0),
            ("h", "redLED_C", "hidden", None, None),
            ("u", "greenLED", "unclear", None, None),
            ("u", "redLED_C", "placed", 7.0, 7.0),
            ("absent", "greenLED", "placed", 1.0, 1.0),
        ],
        columns=["image_id", "keypoint", "state", "x", "y"],
    )
    table = with_checked_leds(points, checked).set_index(["image_id", "keypoint"])
    assert table.loc[("h", "greenLED"), ["x", "y"]].tolist() == [12.0, 11.0]
    assert table.loc[("h", "redLED_C"), "state"] == "hidden"
    assert table.loc[("h", "tailBase"), "x"] == 50.0  # body points are kept
    assert ("u", "greenLED") not in table.index  # unclear: not judged
    assert table.loc[("u", "redLED_C"), "x"] == 7.0  # the older label left it blank
    assert table.loc[("other", "greenLED"), "x"] == 1.0
    assert "absent" not in table.index.get_level_values("image_id")
    assert len(table) == 5 and table.index.is_unique


def test_rates_at_one_confidence_come_with_a_range_over_animals_and_videos():
    rows = [
        (f"{animal}{video}{i}", animal, f"{animal}{video}", k, True, c, ok, not ok)
        for animal, good in (("r1", 10), ("r2", 6))
        for video in "ab"
        for i in range(10)
        for k, c in (("greenLED", 0.9), ("tailBase", 0.3))
        for ok in [i < good]
    ]
    columns = ["image_id", "animal", "video", "keypoint", "placed", "confidence"]
    scored = pd.DataFrame(rows, columns=[*columns, "usable", "wrong"])
    table = summarize_at(scored, 0.5, draws=200).set_index("keypoint")
    led = table.loc["greenLED"]
    assert (led.animals, led.points) == (2, 40)
    assert led.usable == pytest.approx(0.8) and led.wrong == pytest.approx(0.2)
    # the draws hold one rat twice, or both
    assert (led.usable_low, led.usable_high) == pytest.approx((0.6, 1.0))
    tail = table.loc["tailBase"]  # never confident
    assert (tail.usable, tail.wrong, tail.usable_high) == (0, 0, 0)
    assert table.loc["all", ["points", "usable", "wrong"]].tolist() == [80, 0.4, 0.1]


def test_hard_frames_are_counted_for_each_kind_of_difficulty():
    columns = ["image_id", "keypoint", "placed", "confidence", "usable", "wrong"]
    rows = [
        ("a", "greenLED", True, 0.9, True, False),
        ("a", "redLED_C", False, 0.9, False, True),  # found though hidden
        ("b", "greenLED", True, 0.2, True, False),  # right, but not confident
        ("b", "redLED_C", False, 0.2, False, True),
        ("b", "tailBase", True, 0.9, True, False),  # not an LED
        ("c", "greenLED", True, 0.9, True, False),  # not a hard frame
    ]
    tags = pd.DataFrame(
        {"image_id": ["a", "b", "a"], "tag": ["wire_near", "wire_near", "reflection"]}
    )
    scored = pd.DataFrame(rows, columns=columns)
    table = summarize_hard(scored, tags, 0.5).set_index("tag")
    wire = table.loc["wire_near"]
    assert wire[["frames", "points", "placed", "usable", "wrong"]].tolist() == [
        *(2, 4, 2, 1, 1)
    ]
    assert (wire.usable_rate, wire.wrong_rate) == (0.5, 0.25)
    assert table.loc["reflection", "points"] == 2
