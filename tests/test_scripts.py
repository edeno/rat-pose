"""The scripts that train, score and save a model, run as people run them."""

import json
import runpy
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rat_pose import report
from rat_pose.keypoints import KEYPOINTS

SCRIPTS = Path(__file__).parents[1] / "scripts"
PLACES = {
    "greenLED": 50.0,
    "redLED_C": 52.0,
    "tailBase": 31.0,
    "tailMid": 20.0,
    "hindJointL": 35.0,
    "head": 49.0,
    "forelimbL": 45.0,
}
# rat, split, rig, number of frames, whether the lab labelled them
RATS = [
    ("r1", "train", "maze", 3, 0),
    ("r2", "train", "hexmaze", 6, 1),
    ("v1", "val", "maze", 25, 1),
    ("t1", "test_new_animal", "maze", 25, 1),
]
BLANK_RED = ["r21", "t117"]


@pytest.fixture
def run_script(monkeypatch):
    def run(name, *words):
        monkeypatch.setattr("sys.argv", [name, *map(str, words)])
        runpy.run_path(str(SCRIPTS / f"{name}.py"), run_name="__main__")

    return run


@pytest.fixture
def data(tmp_path):
    """A small built dataset, with the pictures that have a scene channel."""
    folder = tmp_path / "data"
    (folder / "with_scene").mkdir(parents=True)
    rows, points = [], []
    for animal, split, rig, n, projects in RATS:
        for i in range(n):
            name = f"{animal}{i}"
            path = folder / f"{name}.png"
            Image.new("RGB", (80, 60), (i, 0, 0)).save(path)
            shown = folder / "with_scene" / path.name
            Image.new("RGBA", (80, 60), (i, 0, 0, 9)).save(shown)
            video = f"{animal}v{i % 2}"
            rows.append((name, str(path), animal, rig, video, [video], split, projects))
            points += [
                (name, k, x, 30.0, "placed")
                for k, x in PLACES.items()
                if not (k == "redLED_C" and name in BLANK_RED)
            ]
    columns = ["image_id", "path", "animal", "environment", "video", "all_videos"]
    images = pd.DataFrame(rows, columns=[*columns, "split", "project_count"])
    images.assign(width=80, height=60).to_parquet(folder / "images.parquet")
    points = pd.DataFrame(points, columns=["image_id", "keypoint", "x", "y", "state"])
    points.to_parquet(folder / "points.parquet")
    none = pd.DataFrame({"image_id": [], "keypoint": []})
    none.to_csv(folder / "conflicts.csv", index=False)
    return folder


@pytest.fixture
def trained(monkeypatch):
    """What DeepLabCut's training was given, by a training that only takes notes."""
    import torch
    from deeplabcut.pose_estimation_pytorch.apis import training

    seen = {}

    def train(loader, config, task, device, transform, **_):
        seen.update(transform=transform, task=task, config=config)

    monkeypatch.setattr(training, "train", train)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "abc\n")
    return seen


def states(folder):
    """Visibility of each point by frame, and how often each frame is repeated."""
    coco = json.loads((folder / "annotations/train.json").read_text())
    names = [Path(i["file_name"]).stem for i in coco["images"]]
    found = {
        name: dict(zip(KEYPOINTS, a["keypoints"][2::3], strict=True))
        for name, a in zip(names, coco["annotations"], strict=True)
    }
    return coco, found, pd.Series(names).value_counts()


def replayed(tmp_path):
    """An earlier model's answers: a point of the standard set, and a retired one."""
    made = pd.DataFrame(
        [("r20", "nose", 55.0, 30.0, 0.9), ("r20", "back", 40.0, 30.0, 0.9)]
        + [("r20", "hindJointR", 35.0, 30.0, 0.9)],
        columns=["image_id", "keypoint", "x", "y", "confidence"],
    )
    made.to_parquet(tmp_path / "made.parquet")
    return tmp_path / "made.parquet"


def test_pose_training_gets_what_was_asked_for(
    data, trained, run_script, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "rat_pose.training_data.replay_points",
        lambda points, made: made[["image_id", "keypoint", "x", "y"]],
    )
    options = "--epochs 5 --start imagenet --vary --mirror --scene --standard"
    options += " --tail-room --repeat-added 2"
    places = ["--data", data, "--runs", tmp_path / "runs"]
    replay = ["--replay", replayed(tmp_path)]
    run_script(
        "train_shared", "x", "--part", "pose", *options.split(), *places, *replay
    )
    coco, found, times = states(tmp_path / "runs/x/pose")
    assert set(found) == {f"r1{i}" for i in range(3)} | {f"r2{i}" for i in range(6)}
    assert all("with_scene" in image["file_name"] for image in coco["images"])
    assert times["r10"] == 2 * 2 and times["r20"] == 1  # half the frames, and our own
    placed, hidden, ignored = 2, 0, -1
    assert found["r20"]["redLED_C"] == placed and found["r21"]["redLED_C"] == hidden
    assert found["r20"]["head"] == found["r20"]["hindJointL"] == ignored
    assert found["r10"]["forelimbL"] == placed
    assert found["r20"]["forelimbL"] == ignored  # at the shoulder in the hex maze
    assert found["r20"]["nose"] == placed and found["r20"]["back"] == ignored
    assert found["r20"]["hindJointR"] == ignored  # the model's hip may be the old one
    kinds = [type(t).__name__ for t in trained["transform"].transform.transforms]
    assert any("Flip" in kind for kind in kinds)
    record = json.loads((tmp_path / "runs/x/pose/run.json").read_text())
    assert record["animals"] == ["r1", "r2"] and record["entries"] == times.sum()


def test_finder_training_learns_boxes_with_room_for_the_tail(
    data, trained, run_script, tmp_path
):
    options = ["--epochs", 5, "--start", "imagenet", "--data", data]
    options += ["--runs", tmp_path / "runs", "--part", "detector"]
    run_script("train_shared", "tight", *options)
    run_script("train_shared", "roomy", *options, "--tail-room")
    widths = {}
    for run in ("tight", "roomy"):
        coco, found, _ = states(tmp_path / f"runs/{run}/detector")
        assert set(found) == {f"r1{i}" for i in range(3)} | {f"r2{i}" for i in range(6)}
        widths[run] = max(a["bbox"][2] for a in coco["annotations"])
    assert widths["roomy"] > widths["tight"]
    assert trained["task"].name == "DETECT"


def test_the_test_score_counts_what_it_says(data, run_script, tmp_path, monkeypatch):
    folder = tmp_path / "runs/x/test/pose030_finder010_room"
    folder.mkdir(parents=True)
    names = [f"t1{i}" for i in range(25)]
    made = pd.DataFrame(
        [
            (name, k, x, 30.0, 0.9 if i >= 5 else 0.4)  # five unsure frames
            for i, name in enumerate(names)
            for k, x in (("greenLED", 50.0), ("redLED_C", 52.0), ("tailBase", 41.0))
        ],
        columns=["image_id", "keypoint", "x", "y", "confidence"],
    )
    box = dict(box_x=0.0, box_y=0.0, box_w=80.0, box_h=60.0, box_score=1.0)
    made.assign(**box).to_parquet(folder / "predictions.parquet")
    checked = pd.DataFrame(
        [("t118", "greenLED", "hidden", np.nan, np.nan)],
        columns=["image_id", "keypoint", "state", "x", "y"],
    )
    tags = pd.DataFrame({"image_id": ["t118"], "tag": ["bar"]})
    monkeypatch.setattr(report, "load_hard_frames", lambda: (checked, tags))
    options = "--pose 30 --finder-run room --finder 10".split()
    run_script("score_test", "x", *options, "--data", data, "--runs", tmp_path / "runs")
    scores = pd.read_csv(folder / "scores.csv").set_index("keypoint")
    assert scores.usable["greenLED"] == pytest.approx(19 / 24)  # one was checked hidden
    assert scores.usable["redLED_C"] == pytest.approx(19 / 24)  # one is blank
    assert scores.wrong["redLED_C"] == pytest.approx(1 / 25)
    assert scores.wrong["tailBase"] == pytest.approx(20 / 25)  # 10 px off, 20 px long


def test_choosing_a_snapshot_scores_the_validation_rats(
    data, run_script, tmp_path, monkeypatch
):
    monkeypatch.setattr(report, "load_hard_frames", lambda: pytest.fail("test frames"))
    for part, epochs in (("pose", (10, 20)), ("detector", (5,))):
        folder = tmp_path / "runs/x" / part
        (folder / "train").mkdir(parents=True)
        (folder / "run.json").write_text("{}")
        for epoch in epochs:
            (folder / f"train/snapshot-{epoch:03}.pt").touch()
    config = tmp_path / "runs/x/pose/train/pytorch_config.yaml"
    config.write_text("model: {backbone: {type: x}}\n")
    asked = []

    def run_shared(images, config, pose, finder, device):
        asked.append(images)
        off = 0.0 if pose.name == "snapshot-010.pt" else 15.0  # the later one is worse
        rows = [
            (image, k, x + off, 30.0, 0.9)
            for image in images.image_id
            for k, x in PLACES.items()
        ]
        columns = ["image_id", "keypoint", "x", "y", "confidence"]
        box = dict(box_x=0.0, box_y=0.0, box_w=80.0, box_h=60.0, box_score=1.0)
        return pd.DataFrame(rows, columns=columns).assign(**box)

    monkeypatch.setattr("rat_pose.predict.run_shared", run_shared)
    run_script("choose_snapshot", "x", "--data", data, "--runs", tmp_path / "runs")
    seen = {name for images in asked for name in images.image_id}
    assert seen == {f"v1{i}" for i in range(25)}
    summary = pd.read_csv(tmp_path / "runs/x/val/summary.csv")
    assert summary.pose[summary.chosen].tolist() == [10]


def test_a_saved_model_has_each_part_in_its_place(run_script, tmp_path):
    from rat_pose.model import load_model
    from rat_pose.train import build_config

    pose, finder = tmp_path / "runs/x/pose", tmp_path / "runs/room/detector"
    build_config(pose, 1, 0, None)
    (finder / "train").mkdir(parents=True)
    (pose / "train/snapshot-030.pt").write_text("pose")
    (finder / "train/snapshot-010.pt").write_text("finder")
    for part in (pose, finder):
        (part / "run.json").write_text(json.dumps({"part": part.name}))
    options = "--pose 30 --finder-run room --finder 10".split()
    run_script(
        "save_model", "x", tmp_path / "m-1", *options, "--runs", tmp_path / "runs"
    )
    model = load_model(tmp_path / "m-1")
    assert (model.pose.read_text(), model.finder.read_text()) == ("pose", "finder")
    assert model.info["pose_run"] == {"part": "pose"}
    assert model.info["finder_run"] == {"part": "detector"}
