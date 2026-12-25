import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import VIDEO, write_csv, write_image

from rat_pose import build
from rat_pose.added import COLUMNS, load_added
from rat_pose.keypoints import HEAD, KEYPOINTS, canonical_name
from rat_pose.merge import merge_labels
from rat_pose.metadata import environment_lookup, parse_video, unify_environment
from rat_pose.predict import SUPERANIMAL_NAMES
from rat_pose.report import load_hard_frames
from rat_pose.sources import find_projects, parse_dlc_csv, read_sources
from rat_pose.splits import (
    SplitError,
    assign_splits,
    hold_out_practice_rigs,
    load_split_config,
    validate_splits,
)


def test_parse_dlc_csv(tmp_path):
    coords = [[[1.5, 2], [np.nan, np.nan]], [[3, 4], [5, 6]]]
    parsed = []
    for split_index in (True, False):
        path = tmp_path / str(split_index) / "CollectedData_a.csv"
        path.parent.mkdir()
        write_csv(
            path,
            ["nose", "tailBase"],
            ["a.png", "b.png"],
            coords,
            split_index=split_index,
        )
        parsed.append(parse_dlc_csv(path))
    pd.testing.assert_frame_equal(*parsed)
    assert parsed[0].values.tolist() == [
        ["a.png", "nose", 1.5, 2.0],
        ["b.png", "nose", 3.0, 4.0],
        ["b.png", "tailBase", 5.0, 6.0],
    ]


def test_names_unified_dropped_and_unknown():
    assert canonical_name("redLED") == "redLED_C"
    assert canonical_name("hood base") == "hoodBase"
    assert canonical_name("body") is None
    with pytest.raises(KeyError, match="snoot"):
        canonical_name("snoot")


def test_a_name_can_mean_another_point_in_one_labellers_projects():
    """One labeller calls the hip ``hindlimb``; elsewhere that name is the paw."""
    theirs, other = "/a/IHKA_run_SA-ab12-2025-10-22", "/a/run-ab1-2025-01-01"
    for side in "LR":
        assert canonical_name(f"hindlimb{side}", theirs) == f"hindJoint{side}"
        assert canonical_name(f"hindlimb{side}", other) == f"hindlimb{side}"
    assert canonical_name("hood base", theirs) == "hoodBase"
    row = dict(width=9, height=9, path="p", folder=VIDEO, labeler="a", x=1.0, y=1.0)
    rows = [
        dict(row, image_id=i, source_project=p, source_keypoint="hindlimbL")
        for i, p in [("i", theirs), ("j", other)]
    ]
    _, points, _ = merge_labels(pd.DataFrame(rows))
    assert points.keypoint.tolist() == ["hindJointL", "hindlimbL"]


def test_animals_can_be_left_out():
    images = pd.DataFrame(
        {"animal": ["a", "b"], "environment": "sleep-box", "view": "top"}
    )
    config = load_split_config() | {"excluded": ["b"]}
    assert assign_splits(images, config).split.tolist() == ["train", "excluded"]


def test_head_points():
    assert {"greenLED", "redLED_C", "nose"} <= HEAD
    assert "tailBase" not in HEAD


def test_parse_video():
    assert parse_video("20230101_ratA_02_r1") == ("20230101", "rata", 2)
    assert parse_video("demo") is None


def test_environment_spellings_and_ambiguity():
    assert unify_environment("Fork track") == "fork-track"
    assert unify_environment("Fork-Track") == "fork-track"
    assert unify_environment("fork maze") == "fork-maze"  # a different room
    assert unify_environment("SleepBox") == unify_environment("sleep box")
    assert unify_environment("sleepbox") == "sleep-box"
    assert unify_environment("msaze") == "maze"  # a typing error in the database
    assert unify_environment("none") is None
    epochs = pd.DataFrame(
        {
            "nwb_file_name": [
                "ratA20230101_.nwb",
                "ratA20230101_.nwb",
                "b120230101.nwb",
            ],
            "epoch": [2, 2, 1],
            "task_environment": ["hexmaze", "fork maze", "SleepBox"],
        }
    )
    lookup = environment_lookup(epochs)
    assert ("20230101", "rata", 2) not in lookup  # two answers, so no answer
    assert lookup[("20230101", "b1", 1)] == "sleep-box"


def test_a_rat_whose_number_looks_like_a_year_is_found():
    names = ["L1920250930_.nwb", "kf2020170302_.nwb", "L1020251003_.nwb"]
    epochs = pd.DataFrame({"nwb_file_name": names, "epoch": 2})
    lookup = environment_lookup(epochs.assign(task_environment="maze"))
    rats = {("20250930", "l19", 2), ("20170302", "kf20", 2), ("20251003", "l10", 2)}
    assert set(lookup) == rats


def test_merge_duplicates(projects):
    sources, report = read_sources([projects])
    assert report.empty
    images, points, conflicts = merge_labels(sources)
    assert len(images) == 2
    shared = images.loc[images.project_count == 2].iloc[0]
    xy = points[points.image_id == shared.image_id].set_index("keypoint")
    assert xy.loc["greenLED", ["x", "y"]].tolist() == [52, 51]
    assert xy.loc["redLED_C", ["x", "y"]].tolist() == [60, 50]
    assert "tailBase" not in xy.index
    assert conflicts.keypoint.unique().tolist() == ["tailBase"]
    assert len(conflicts) == 2
    # the blank point is absent, not a row
    other = points[points.image_id != shared.image_id]
    assert set(other.keypoint) == {"greenLED", "tailBase"}
    assert images.video.unique().tolist() == ["20230101_rata_2"]


def test_copied_labels_do_not_outvote():
    """Two copies of one label count once against a third, different label."""
    base = dict(
        image_id="i",
        width=100,
        height=100,
        path="p",
        folder=VIDEO,
        source_keypoint="nose",
        labeler="a",
    )
    rows = [
        dict(base, source_project=p, x=x, y=10.0)
        for p, x in [("1", 10.0), ("2", 10.0), ("3", 14.0)]
    ]
    _, points, _ = merge_labels(pd.DataFrame(rows))
    assert points.x.tolist() == [12.0]


def test_problem_files_are_reported(projects):
    bad = projects / "two" / "labeled-data" / VIDEO / "CollectedData_bad.csv"
    bad.write_text("not,a,label,file\n")
    (projects / "one" / "labeled-data" / VIDEO / "img2.png").unlink()
    sources, report = read_sources([projects])
    assert set(report.problem) == {"unreadable csv", "missing image"}
    assert sources.image_id.nunique() == 1


def test_labels_that_cannot_be_read_are_reported(projects):
    (projects / "one" / "labeled-data" / VIDEO / "CollectedData_c.h5").touch()
    closed = projects / "two" / "labeled-data" / VIDEO
    closed.chmod(0)
    try:
        _, report = read_sources([projects])
    finally:
        closed.chmod(0o755)
    found = dict(zip(report.problem, report.path, strict=True))
    assert found["folder not readable"] == str(closed)
    assert found["labels only in h5"].endswith("CollectedData_c.h5")


def test_a_missing_source_folder_stops_the_build(projects):
    with pytest.raises(FileNotFoundError, match="gone"):
        find_projects([projects, projects / "gone"])


def test_points_outside_the_image_are_reported(projects):
    """The image is 200 wide and 160 high."""
    write_csv(
        projects / "one" / "labeled-data" / VIDEO / "CollectedData_a.csv",
        ["greenLED", "redLED_C"],
        ["img1.png"],
        [[[180, 100], [100, 180]]],
        split_index=True,
    )
    sources, report = read_sources([projects])
    assert sources.x.max() == 180
    assert report.detail.tolist() == ["redLED_C at (100, 180)"]


@pytest.mark.parametrize(("apart", "kept"), [(9, 1), (11, 0)])
def test_labels_over_ten_pixels_apart_conflict(apart, kept):
    row = dict(image_id="i", width=99, height=99, path="p", labeler="a", y=5.0)
    rows = [
        dict(row, source_keypoint="nose", folder=f, source_project=f, x=x)
        for f, x in [(VIDEO, 5.0), ("20230102_ratB_01", 5.0 + apart)]
    ]
    images, points, _ = merge_labels(pd.DataFrame(rows))
    assert len(points) == kept
    # leaks are looked for under every name the frame was filed under
    assert images.all_videos[0] == ["20230101_rata_2", "20230102_ratb_1"]


CONFIG = {
    "test_new_rig": ["hexmaze", "fork-track"],
    "test_new_animal": ["new1"],
    "val": ["val1"],
    "excluded": [],
    "may_span": ["fork-track"],
    "other_rigs": ["maze"],
}


def image_table(**overrides) -> pd.DataFrame:
    rows = [
        ("a", "t1", "maze", "top", "v1"),
        ("b", "val1", "maze", "top", "v2"),
        ("c", "new1", "maze", "top", "v3"),
        ("d", "t2", "hexmaze", "top", "v4"),
        ("e", "t3", "fork-track", "top", "v5"),
        ("f", "t1", "maze", "side", "v6"),
    ]
    images = pd.DataFrame(
        rows, columns=["image_id", "animal", "environment", "view", "video"]
    )
    for column, values in overrides.items():
        images[column] = values
    return images.assign(all_videos=[[v] for v in images.video])


def test_split_rules():
    splits = assign_splits(image_table(), CONFIG).split.tolist()
    assert splits == [
        "train",
        "val",
        "test_new_animal",
        "test_new_rig",
        "test_new_rig",
        "excluded",
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"image_id": list("abcdda")}, "image"),
        ({"all_videos": [[v] for v in ("v1", "v1", "v3", "v4", "v5", "v6")]}, "video"),
        ({"animal": ["t1", "val1", "new1", "t1", "t3", "t1"]}, "animal"),
    ],
)
def test_split_invariants(change, message):
    images = image_table()
    validate_splits(assign_splits(images, CONFIG), CONFIG)
    leaked = assign_splits(images, CONFIG).assign(**change)
    if message == "image":
        leaked.loc[5, "split"] = "val"
    with pytest.raises(SplitError, match=message):
        validate_splits(leaked, CONFIG)


def test_a_video_nobody_has_looked_at_is_left_out():
    images = image_table()
    images.loc[0, "view"] = "unknown"
    assert assign_splits(images, CONFIG).split[0] == "excluded"


def test_an_unlisted_environment_stops_the_build():
    """A misspelled held-out rig would otherwise go to training."""
    images = image_table()
    images.loc[3, "environment"] = "hex-maze"
    with pytest.raises(SplitError, match="hex-maze"):
        assign_splits(images, CONFIG)
    images.loc[3, "environment"] = None  # not recorded; reported by the build
    assert assign_splits(images, CONFIG).split[3] == "train"


def test_an_animal_cannot_be_in_val_and_test():
    images = image_table(animal=["t1", "val1", "new1", "t2", "val1", "t1"])
    with pytest.raises(SplitError, match="both val and test"):
        validate_splits(assign_splits(images, CONFIG), CONFIG)


def test_held_out_rats_and_rigs():
    """Written out again, so that removing one by mistake is noticed."""
    config = load_split_config()
    assert set(config["val"]) == {"rs45", "sc142", "sc131"}
    assert set(config["test_new_rig"]) == {"hexmaze", "fork-track", "maze"}
    new = {"rs53", "rs58", "rs60", "mango", "sc137", "sc157"}
    assert set(config["test_new_animal"]) == new


def test_frames_filed_under_two_videos(monkeypatch):
    """Only details that every name agrees on are used."""
    monkeypatch.setattr(build, "load_views", lambda: {"20230101_a_1": "top"})
    epochs = pd.DataFrame(
        {
            "nwb_file_name": ["a20230101_.nwb", "b20230101_.nwb"],
            "epoch": 1,
            "task_environment": ["maze", "hexmaze"],
        }
    )
    a, b = "20230101_a_1", "20230101_b_1"
    images = pd.DataFrame({"all_videos": [[a], [a, b], [b]]})
    result = build.describe_images(images, epochs)
    assert result.animal.tolist() == ["a", None, "b"]
    assert result.environment.tolist() == ["maze", None, "hexmaze"]
    assert result["view"].tolist() == ["top", "unknown", "unknown"]


def test_animal_may_train_outside_the_held_out_rig():
    images = image_table(animal=["t3", "val1", "new1", "t2", "t3", "t1"])
    validate_splits(assign_splits(images, CONFIG), CONFIG)


def test_every_name_of_a_video_is_checked():
    """A frame filed under two videos must not link train to test."""
    images = assign_splits(image_table(), CONFIG)
    images["all_videos"] = [["v1", "v3"], ["v2"], ["v3"], ["v4"], ["v5"], ["v6"]]
    with pytest.raises(SplitError, match="video"):
        validate_splits(images, CONFIG)


@pytest.fixture
def out(projects, monkeypatch):
    """An output folder that is ready for a build."""
    out = projects.parent / "data"
    out.mkdir()
    pd.DataFrame(
        {
            "nwb_file_name": ["ratA20230101_.nwb"],
            "epoch": [2],
            "task_environment": ["SleepBox"],
        }
    ).to_parquet(out / "epochs.parquet")
    monkeypatch.setattr(build, "load_views", lambda: {"20230101_rata_2": "top"})
    nothing_added = pd.DataFrame(columns=COLUMNS)
    monkeypatch.setattr(build, "load_added", lambda: nothing_added)
    return out


def test_images_without_shared_keypoints_are_reported(projects, out):
    folder = projects / "two" / "labeled-data" / VIDEO
    write_image(folder / "img3.png", 3)
    write_csv(
        folder / "CollectedData_c.csv",
        ["body"],
        ["img3.png"],
        [[[10, 10]]],
        split_index=True,
    )
    images = build.build_dataset(out, [projects])
    assert len(images) == 2
    assert images.environment.unique().tolist() == ["sleep-box"]
    report = pd.read_csv(out / "report.csv")
    assert (report.problem == "no shared keypoints").sum() == 1
    entries = {
        name: json.loads((out / "annotations" / f"{name}.json").read_text())["images"]
        for name in ("train", "val")
    }
    assert {i["file_name"] for i in entries["train"]} == set(images.path)
    assert entries["val"] == []


def test_the_build_reads_the_labs_own_projects(projects, out, tmp_path, monkeypatch):
    settings = tmp_path / "lab.yaml"
    settings.write_text(f"projects: [{projects}]\nlabellers: {{labeller1: ab12}}\n")
    monkeypatch.setenv("RAT_POSE_LAB", str(settings))
    assert len(build.build_dataset(out)) == 2


def test_the_build_checks_for_leaks(projects, out, monkeypatch):
    def leaky(images, config):
        return images.assign(split=["train", "val"])

    monkeypatch.setattr(build, "assign_splits", leaky)
    with pytest.raises(SplitError, match="video"):
        build.build_dataset(out, [projects])


def test_the_build_corrects_swapped_leds_and_reports_unseen_videos(
    projects, out, monkeypatch
):
    before = build.build_dataset(out, [projects])
    swapped = before.image_id[before.project_count == 2].item()
    monkeypatch.setattr(build, "load_swapped", lambda: {swapped})
    monkeypatch.setattr(build, "load_views", dict)
    images = build.build_dataset(out, [projects])
    points = pd.read_parquet(out / "points.parquet").set_index(["image_id", "keypoint"])
    assert points.x[swapped, "redLED_C"] == 52
    assert set(images.split) == {"excluded"}
    report = pd.read_csv(out / "report.csv")
    assert "view not recorded" in set(report.problem)


DATA = Path(__file__).parents[1] / "data"


@pytest.mark.slow
@pytest.mark.skipif(not (DATA / "images.parquet").exists(), reason="dataset not built")
def test_built_dataset():
    """The real dataset matches an independent count and has no leaks."""
    images, points, _ = build.read_dataset(DATA)
    report = pd.read_csv(DATA / "report.csv")
    left_out = report.problem.isin(["no single animal", "no shared keypoints"]).sum()
    # 30,018 were counted by a separate script on 2026-12-15; people add labels
    assert len(images) + left_out >= 30_018 * 0.99
    config = load_split_config()
    validate_splits(images, config)
    for animal in config["val"] + config["test_new_animal"]:
        assert not images.split[images.animal == animal].eq("train").any()
        assert (images.animal == animal).any()
    for rig in config["test_new_rig"]:
        assert (images.environment == rig).any()
    assert set(images.image_id) == set(points.image_id)
    assert not points.duplicated(["image_id", "keypoint"]).any()
    located = points[["x", "y"]].notna()
    assert located.eq(points.state == "placed", axis=0).all().all()


def test_swapped_leds_are_corrected():
    points = pd.DataFrame(
        {
            "image_id": ["a", "a", "a", "b", "c", "c"],
            "keypoint": [
                "greenLED",
                "redLED_C",
                "nose",
                "greenLED",
                "greenLED",
                "redLED_C",
            ],
            "x": range(6),
        }
    )
    fixed = build.fix_swapped_leds(points, {"a", "b"})
    names = ["redLED_C", "greenLED", "nose", "redLED_C", "greenLED", "redLED_C"]
    assert fixed.keypoint.tolist() == names
    assert fixed.x.tolist() == points.x.tolist()


def test_left_and_right_names_stay_on_their_side():
    names = yaml.safe_load(files("rat_pose").joinpath("keypoints.yaml").read_text())
    for keypoint in names["keypoints"]:
        for alias in keypoint.get("aliases", []):
            if alias[-1] in "LR":
                assert alias[-1] == keypoint["name"][-1]
    for renamed in names["by_scorer"].values():
        assert all(old[-1] == new[-1] for old, new in renamed.items())
    for old, new in SUPERANIMAL_NAMES.items():
        side = {"left": "L", "right": "R"}.get(old.split("_")[0])
        assert side is None or new.endswith(side)


def test_keypoint_order_is_fixed():
    """Trained models return points in this order."""
    assert KEYPOINTS == (
        *("greenLED", "redLED_C", "redLED_L", "redLED_R", "whiteLED"),
        *("tailBase", "tailMid", "tailTip", "nose", "earL", "earR", "head", "back"),
        *("hoodBase", "spine1", "spine2", "spine3", "spine4", "spine5"),
        *("forelimbL", "forelimbR", "hindlimbL", "hindlimbR"),
        *("hindJointL", "hindJointR"),
    )


def test_hard_frames_are_complete():
    leds, tags = load_hard_frames()
    assert leds.image_id.nunique() == 149
    assert not leds.duplicated(["image_id", "keypoint"]).any()
    assert (leds.groupby("keypoint").size() == 149).all()
    assert set(leds.state) == {"placed", "hidden", "unclear"}
    assert (leds[["x", "y"]].notna().all(axis=1) == (leds.state == "placed")).all()
    assert set(tags.image_id) <= set(leds.image_id)
    assert not tags.duplicated().any()


@pytest.mark.slow
@pytest.mark.skipif(not (DATA / "images.parquet").exists(), reason="dataset not built")
def test_hard_frames_are_held_out_and_colours_match_the_older_labels():
    leds, _ = load_hard_frames()
    images, points, _ = build.read_dataset(DATA)
    table = leds.merge(images[["image_id", "split", "width", "height"]])
    assert len(table) == len(leds)
    assert set(table.split) <= {"val", "test_new_rig", "test_new_animal"}
    placed = table[table.state == "placed"]
    assert (
        placed.x.between(0, placed.width) & placed.y.between(0, placed.height)
    ).all()
    old = points.pivot(index="image_id", columns="keypoint", values=["x", "y"])
    agreed = placed[placed.source == "agreed"]
    other = {"greenLED": "redLED_C", "redLED_C": "greenLED"}

    def distance(names):
        there = pd.MultiIndex.from_arrays([agreed.image_id, names])
        x, y = (old[axis].stack().reindex(there).to_numpy() for axis in "xy")
        return np.hypot(agreed.x - x, agreed.y - y)

    same, swapped = distance(agreed.keypoint), distance(agreed.keypoint.map(other))
    assert same.notna().all()
    assert (same[swapped.notna()] < swapped[swapped.notna()]).all()


def test_practice_rigs_leave_training_and_nothing_else_moves():
    config = {"practice_new_rig": ["w"], "practice_unnamed": ["r2"]}
    images = pd.DataFrame(
        {
            "animal": ["r1", "r1", "r2", "r3", "r4", "r5"],
            "environment": ["w", "box", None, None, "w", "w"],
            "split": ["train", "train", "train", "train", "test_new_animal", "val"],
            "all_videos": [["a"], ["b"], ["c"], ["d"], ["e"], ["f"]],
        }
    )
    split = hold_out_practice_rigs(images, config).split.tolist()
    assert split == ["val", "train", "val", "train", "test_new_animal", "val"]
    images.at[1, "all_videos"] = ["b", "a"]
    with pytest.raises(SplitError, match="video"):
        hold_out_practice_rigs(images, config)


def test_corrected_labels_replace_the_old_ones():
    columns = ["image_id", "keypoint", "x", "y"]
    old = [["a", "nose", 1, 1], ["a", "tailBase", 2, 2], ["b", "nose", 3, 3]]
    points = pd.DataFrame(old, columns=columns).assign(state="placed")
    new = [["a", "nose", 5, 6], ["a", "tailBase", None, None], ["a", "earL", 7, 8]]
    new.append(["not in the dataset", "nose", 1, 1])
    corrections = pd.DataFrame(new, columns=columns).assign(decided_by="claude")
    fixed = build.correct_labels(points, corrections)
    result = sorted(fixed[columns].itertuples(index=False, name=None))
    assert result == [("a", "earL", 7, 8), ("a", "nose", 5, 6), ("b", "nose", 3, 3)]
    assert (fixed.state == "placed").all()
    assert fixed.labeler_kind.count() == (fixed.labeler_kind == "claude").sum() == 2
    with pytest.raises(ValueError, match="twice"):
        build.correct_labels(points, pd.concat([corrections, corrections]))


def test_excluded_and_side_views_leave_held_out_splits_too():
    images = image_table(view=["top", "side", "side", "side", "top", "top"])
    split = assign_splits(images, {**CONFIG, "excluded": ["t3"]}).split.tolist()
    assert split[1:5] == ["excluded"] * 4


def test_the_build_applies_corrections_after_swapping_leds(projects, out, monkeypatch):
    image = build.build_dataset(out, [projects]).image_id.iloc[0]
    fix = pd.DataFrame(
        {"image_id": [image], "keypoint": ["greenLED"], "x": [11.0], "y": [12.0]}
    )
    monkeypatch.setattr(build, "load_corrections", lambda: fix)
    monkeypatch.setattr(build, "load_swapped", lambda: {image})
    build.build_dataset(out, [projects])
    points = pd.read_parquet(out / "points.parquet").set_index(["image_id", "keypoint"])
    assert points.x[image, "greenLED"] == 11


def test_corrections_name_known_points():
    corrections = build.load_corrections()
    assert set(corrections.keypoint) <= set(KEYPOINTS)
    assert set(corrections.decided_by) == {"human", "claude"}
    # our own frames are corrected in added_labels.csv; a correction would do nothing
    assert not set(corrections.image_id) & set(load_added().image_id)
