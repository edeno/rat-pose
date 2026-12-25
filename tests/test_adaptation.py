from pathlib import Path

import pandas as pd
import pytest
import torch
from deeplabcut.pose_estimation_pytorch.apis import training
from deeplabcut.pose_estimation_pytorch.task import Task

from rat_pose import adaptation
from rat_pose.adaptation import (
    EPOCHS,
    adapt_finder,
    adapt_pose,
    choose_frames,
    finder_entries,
    load_adaptation_videos,
    mix_frames,
)
from rat_pose.coco import body_lengths, to_coco
from rat_pose.keypoints import KEYPOINTS
from rat_pose.scene import SceneTransform
from rat_pose.train import build_config


def image_table():
    videos = ["a"] * 30 + ["b"] * 30 + ["c"] * 30 + ["d"] * 5
    return pd.DataFrame(
        {
            "image_id": [f"i{i:03}" for i in range(len(videos))],
            "animal": "r1",
            "environment": ["box"] * 90 + ["maze"] * 5,
            "video": videos,
            "all_videos": [[v] for v in videos],
        }
    )


def test_frames_are_spread_and_nested():
    images = image_table()
    ten = choose_frames(images, ["a", "b"], 10)
    fifty = choose_frames(images, ["a", "b"], 50)
    counts = images.set_index("image_id").video[fifty].value_counts()
    assert counts.to_dict() == {"a": 25, "b": 25}
    assert len(set(fifty)) == 50
    assert set(ten) <= set(fifty)
    assert ten != choose_frames(images, ["a", "b"], 10, seed=1)


def test_unknown_video_raises():
    with pytest.raises(ValueError, match="nope"):
        choose_frames(image_table(), ["a", "nope"], 10)


def test_only_the_animals_own_frames_are_tested():
    images = image_table()
    images.loc[60:69, "animal"] = "r2"
    test = adaptation.test_frames(images, "r1", ["a", "b"])
    assert set(test.animal) == {"r1"} and len(test) == 20


def test_no_shared_video():
    images = image_table()
    images.at[60, "all_videos"] = ["c", "a"]  # one frame also filed under video a
    test = adaptation.test_frames(images, "r1", ["a", "b"])
    assert set(test.video) == {"c"}  # not d, an environment that supplied nothing
    assert len(test) == 29


def coco_of(prefix, n):
    return {
        "images": [{"id": i, "file_name": f"{prefix}{i}"} for i in range(1, n + 1)],
        "annotations": [
            {"id": i, "image_id": i, "bbox": f"{prefix}{i}"} for i in range(1, n + 1)
        ],
        "categories": ["rat"],
    }


def test_mix_repeats_new_frames_evenly_and_known_ones_not():
    # 250 steps are 13 in each of the 20 parts, with 8 images each
    mixed = mix_frames(coco_of("new", 7), coco_of("base", 60), 250, 0.5)
    names = pd.Series([i["file_name"] for i in mixed["images"]])
    counts = names.value_counts()
    new = counts[counts.index.str.startswith("new")]
    base = counts[counts.index.str.startswith("base")]
    assert new.sum() == base.sum() == 52
    assert len(new) == 7 and new.max() - new.min() <= 1
    assert base.max() == 1
    files = {i["id"]: i["file_name"] for i in mixed["images"]}
    assert (
        len(files) == len({a["id"] for a in mixed["annotations"]}) == 104
    )  # 13 a part, 8 each
    assert all(files[a["image_id"]] == a["bbox"] for a in mixed["annotations"])


def test_mix_without_known_frames():
    mixed = mix_frames(coco_of("new", 3), None, 60, 0)
    names = pd.Series([i["file_name"] for i in mixed["images"]])
    assert names.value_counts().to_dict() == {"new1": 8, "new2": 8, "new3": 8}
    with pytest.raises(ValueError, match="needs those frames"):
        mix_frames(coco_of("new", 3), None, 30, 0.5)


@pytest.mark.parametrize("scene", [False, True])
def test_a_model_is_adapted_with_the_input_it_knows(tmp_path, monkeypatch, scene):
    """Older names are translated, and only a scene model gets the scene channel."""
    build_config(tmp_path, 1, 0, None, scene=scene)
    config = tmp_path / "train" / "pytorch_config.yaml"
    config.write_text(config.read_text().replace("- redLED_C", "- redLED"))
    assert "- redLED\n" in config.read_text()
    torch.save({"model": {}}, tmp_path / "start.pt")
    images = pd.DataFrame(
        {"image_id": ["a"], "path": ["a.png"], "width": 800, "height": 600}
    ).assign(animal="r1", environment="maze")
    points = [("greenLED", 400.0), ("redLED_C", 410.0), ("tailBase", 300.0)]
    points = pd.DataFrame(
        [("a", name, x, 300.0, "placed") for name, x in points],
        columns=["image_id", "keypoint", "x", "y", "state"],
    )
    coco = to_coco(images, points, body_lengths(images, points))
    names, runner = [], {}

    def train(loader, settings, *_, transform, snapshot_path, **__):
        assert snapshot_path.exists()
        assert isinstance(transform, SceneTransform) == scene
        changes = (transform.transform if scene else transform).transforms
        assert "RandomRotate90" in {type(change).__name__ for change in changes}
        runner.update(settings["runner"])
        names.extend(loader.model_cfg["metadata"]["bodyparts"])
        (tmp_path / "new/train" / f"snapshot-{EPOCHS:03}.pt").touch()

    monkeypatch.setattr(training, "train", train)
    adapt_pose(tmp_path / "new", coco, config, tmp_path / "start.pt", 1e-5)
    assert names == list(KEYPOINTS)
    assert runner["optimizer"]["params"]["lr"] == 1e-5
    rates = [rate for (rate,) in runner["scheduler"]["params"]["lr_list"]]
    assert rates == pytest.approx([1e-6, 1e-7])


def test_the_finder_continues_from_its_weights_at_the_given_rate(tmp_path, monkeypatch):
    build_config(tmp_path, 1, 0, None)
    config = tmp_path / "train" / "pytorch_config.yaml"
    torch.save({"model": {"layer": 1}, "optimizer": "old"}, tmp_path / "start.pt")
    images = pd.DataFrame(
        {"image_id": ["a"], "path": ["a.png"], "width": 800, "height": 600}
    ).assign(animal="r1", environment="maze")
    points = pd.DataFrame(
        [
            ("a", name, x, 300.0, "placed")
            for name, x in [("back", 400.0), ("tailBase", 300.0)]
        ],
        columns=["image_id", "keypoint", "x", "y", "state"],
    )
    coco = to_coco(images, points, body_lengths(images, points))
    seen = {}

    def train(loader, settings, task, *, snapshot_path, **__):
        seen["task"] = task
        seen["start"] = torch.load(snapshot_path, weights_only=False)
        seen["settings"] = settings
        assert settings is loader.model_cfg["detector"]
        (tmp_path / "new/train" / f"snapshot-detector-{EPOCHS:03}.pt").touch()

    monkeypatch.setattr(training, "train", train)
    new = adapt_finder(tmp_path / "new", coco, config, tmp_path / "start.pt", 3e-5)
    assert new == tmp_path / "new/train" / f"snapshot-detector-{EPOCHS:03}.pt"
    assert seen["task"] == Task.DETECT
    assert seen["start"] == {"model": {"layer": 1}}  # not the old, low learning rate
    assert seen["settings"]["runner"]["optimizer"]["params"]["lr"] == 3e-5
    assert seen["settings"]["train_settings"]["epochs"] == EPOCHS
    assert not (tmp_path / "new/start.pt").exists()


def test_only_frames_with_a_labelled_body_teach_the_finder():
    images = pd.DataFrame(
        {"image_id": ["a", "b"], "path": ["a.png", "b.png"], "width": 800}
    ).assign(height=600, animal="r1", environment="maze", video="v")
    rows = [
        ("a", "greenLED", 400.0),
        ("a", "tailBase", 300.0),
        ("b", "greenLED", 100.0),
    ]
    points = pd.DataFrame(
        [(i, name, x, 300.0, "placed") for i, name, x in rows],
        columns=["image_id", "keypoint", "x", "y", "state"],
    )
    lengths = body_lengths(images, points)
    entries = finder_entries(images, points, lengths, steps=40)
    # 40 steps are 2 in each of the 20 parts, with 8 images each
    assert [i["file_name"] for i in entries["images"]] == ["a.png"] * 16
    head_only = points[points.image_id == "b"]
    assert finder_entries(images, head_only, lengths, steps=40) is None


DATA = Path(__file__).parents[1] / "data/images.parquet"


@pytest.mark.slow
@pytest.mark.skipif(not DATA.exists(), reason="dataset not built")
def test_real_sets_leave_frames_to_test_on():
    images = pd.read_parquet(DATA)
    for animal, videos in load_adaptation_videos().items():
        mine = images[images.animal == animal]
        assert set(mine.split) <= {"test_new_animal", "val"}
        assert len(choose_frames(mine, videos, 50)) >= 49
        test = adaptation.test_frames(images, animal, videos)
        rigs = mine.environment[mine.video.isin(videos)]
        assert set(test.environment) == set(rigs)
        assert len(test) >= 50
