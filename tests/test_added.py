"""Frames we labelled ourselves join the merged dataset."""

import hashlib

import pandas as pd
import pytest
from PIL import Image

from rat_pose import build
from rat_pose.added import COLUMNS, add_labels, load_added
from rat_pose.splits import SplitError
from rat_pose.training_data import hide_led_blanks

IMAGES = pd.DataFrame(
    {
        "image_id": ["old"],
        "path": ["old.png"],
        "width": [10],
        "height": [10],
        "video": ["20250101_rs1_2"],
        "all_videos": [["20250101_rs1_2"]],
    }
)
POINTS = pd.DataFrame(
    {"image_id": ["old"], "keypoint": ["nose"], "x": [1.0], "y": [2.0]}
).assign(state="placed")


@pytest.fixture
def frame(tmp_path):
    """One 40 by 30 frame saved under its id, with a placed and a hidden point."""
    path = tmp_path / "frame.png"
    Image.new("RGB", (40, 30), (9, 9, 9)).save(path)
    image_id = hashlib.md5(path.read_bytes()).hexdigest()
    path.rename(tmp_path / f"{image_id}.png")
    start = [image_id, "20250129_RS25_04_r2", 77]
    end = ["lab", "model", "person"]
    rows = [
        [*start, "tailBase", "placed", 39.0, 29.0, *end],
        [*start, "greenLED", "hidden", None, None, *end],
    ]
    return tmp_path, pd.DataFrame(rows, columns=COLUMNS)


def test_added_frames_join_with_their_hidden_points(frame):
    folder, added = frame
    images, points = add_labels(IMAGES, POINTS, added, folder)
    new = images.iloc[1]
    assert len(images) == 2
    assert (new.width, new.height, new.video) == (40, 30, "20250129_rs25_4")
    assert new.all_videos == ["20250129_rs25_4"]
    states = points.set_index(["image_id", "keypoint"]).state
    assert states[new.image_id, "tailBase"] == "placed"
    assert states[new.image_id, "greenLED"] == "hidden"
    assert points.iloc[0].keypoint == "nose"
    disputed = pd.DataFrame(columns=["image_id", "keypoint"])
    training = hide_led_blanks(images, points, disputed)
    assert not training.duplicated(["image_id", "keypoint"]).any()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: pd.concat([t, t]), "twice"),
        (lambda t: t.assign(x=t.x + 5), "outside"),
        (lambda t: t.assign(x=None), "outside"),
        (lambda t: t.assign(image_id="old"), "already"),
    ],
)
def test_bad_added_points_are_refused(frame, change, message):
    folder, added = frame
    with pytest.raises(ValueError, match=message):
        add_labels(IMAGES, POINTS, change(added), folder)


def test_a_changed_frame_is_refused(frame):
    folder, added = frame
    Image.new("RGB", (40, 30)).save(folder / f"{added.image_id[0]}.png")
    with pytest.raises(ValueError, match="not the frame"):
        add_labels(IMAGES, POINTS, added, folder)


def test_added_frames_must_be_in_training():
    images = pd.DataFrame({"image_id": ["a", "b"], "split": ["train", "val"]})
    build.require_training(images, {"a"})
    with pytest.raises(SplitError, match="b"):
        build.require_training(images, {"a", "b"})


def test_our_table_has_the_expected_columns():
    table = load_added()
    assert list(table.columns) == COLUMNS
    assert set(table.state) <= {"placed", "hidden"}


def test_the_build_trains_on_our_own_frames(projects, frame, tmp_path, monkeypatch):
    folder, added = frame
    out, (name, *_) = tmp_path / "data", added.image_id
    (out / "added").mkdir(parents=True)
    (folder / f"{name}.png").rename(out / "added" / f"{name}.png")
    epochs = {"nwb_file_name": ["ratA20230101_.nwb", "RS2520250129_.nwb"]}
    epochs = pd.DataFrame(epochs | {"epoch": [2, 4], "task_environment": "sleep-box"})
    epochs.to_parquet(out / "epochs.parquet")
    views = {"20230101_rata_2": "top", "20250129_rs25_4": "top"}
    monkeypatch.setattr(build, "load_added", lambda: added)
    monkeypatch.setattr(build, "load_views", lambda: views)
    images = build.build_dataset(out, [projects])
    assert images.split[images.image_id == name].tolist() == ["train"]
    points = pd.read_parquet(out / "points.parquet")
    assert set(points.state[points.image_id == name]) == {"placed", "hidden"}

    del views["20250129_rs25_4"]
    with pytest.raises(SplitError, match=name):
        build.build_dataset(out, [projects])
