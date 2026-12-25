import numpy as np
import pytest
import yaml

from rat_pose.keypoints import KEYPOINTS
from rat_pose.train import (
    build_config,
    mirror_images,
    varied_finder_transform,
    varied_transform,
    varied_whole_transform,
)


@pytest.mark.usefixtures("dlc")
def test_config_teaches_hidden_points_and_starts_from_superanimal(tmp_path):
    weights = {"pose": tmp_path / "pose.pt", "detector": tmp_path / "detector.pt"}
    config = build_config(tmp_path, epochs=10, seed=3, weights=weights, crop=384)
    for mode in ("train", "inference"):
        size = config["data"][mode]["top_down_crop"]
        assert (size["width"], size["height"]) == (384, 384)
    assert list(config["metadata"]["bodyparts"]) == list(KEYPOINTS)
    head = config["model"]["heads"]["bodypart"]
    assert head["target_generator"]["gradient_masking"] is False
    start = config["train_settings"]["weight_init"]
    assert str(start["snapshot_path"]) == str(weights["pose"])
    assert start["with_decoder"] is False
    assert config["runner"]["scheduler"]["params"]["milestones"] == [8, 10]
    finder = config["detector"]["train_settings"]["weight_init"]
    assert str(finder["detector_snapshot_path"]) == str(weights["detector"])


@pytest.mark.usefixtures("dlc")
def test_a_whole_frame_model_has_no_finder_and_the_same_label_rules(tmp_path):
    config = build_config(tmp_path, epochs=10, seed=3, weights=None, whole_frame=True)
    saved = yaml.safe_load((tmp_path / "train" / "pytorch_config.yaml").read_text())
    assert saved["method"] == "bu" and saved["detector"] is None
    assert saved["data"]["train"]["top_down_crop"] is None
    assert list(config["metadata"]["bodyparts"]) == list(KEYPOINTS)
    head = saved["model"]["heads"]["bodypart"]
    assert head["target_generator"]["gradient_masking"] is False
    assert saved["train_settings"]["epochs"] == 10
    assert saved["runner"]["snapshots"]["save_epochs"] == 2
    with pytest.raises(ValueError, match="SuperAnimal"):
        build_config(
            tmp_path / "b", 10, 3, {"pose": "p", "detector": "d"}, whole_frame=True
        )


@pytest.mark.usefixtures("dlc")
def test_hidden_points_are_trained_and_unlabelled_ones_are_not(tmp_path):
    torch = pytest.importorskip("torch")
    from deeplabcut.pose_estimation_pytorch.models.target_generators import (
        TARGET_GENERATORS,
    )

    config = build_config(tmp_path, epochs=1, seed=0, weights=None)
    settings = dict(config["model"]["heads"]["bodypart"]["target_generator"])
    generator = TARGET_GENERATORS.build(settings)
    n = len(KEYPOINTS)
    points = np.full((1, 1, n, 3), -1.0)
    points[0, 0, 0] = [32, 32, 2]
    points[0, 0, 1] = 0
    maps = {
        "heatmap": torch.zeros(1, n, 16, 16),
        "locref": torch.zeros(1, 2 * n, 16, 16),
    }
    target = generator(4, maps, {"keypoints": torch.tensor(points)})["heatmap"]
    weights = target["weights"].expand(1, n, 16, 16)
    assert target["target"][0, 0].max() > 0.9
    assert target["target"][0, 1].max() == 0
    assert (weights[0, 1] > 0).all()
    assert (weights[0, 2] == 0).all()


@pytest.mark.usefixtures("dlc")
def test_both_halves_get_their_settings(tmp_path):
    """Read back from the file that DeepLabCut trains from."""
    build_config(tmp_path, 100, 3, None, batch=16)
    config = yaml.safe_load((tmp_path / "train" / "pytorch_config.yaml").read_text())
    assert config["data"]["train"]["hflip"] is None  # would swap left and right
    for part, drops in ((config, [80, 95]), (config["detector"], [80])):
        settings, runner = part["train_settings"], part["runner"]
        assert (settings["epochs"], settings["seed"]) == (100, 3)
        assert settings["batch_size"] == 16
        assert runner["scheduler"]["params"]["milestones"] == drops
        assert runner["snapshots"]["save_epochs"] == 20
        assert runner["snapshots"]["max_snapshots"] == 6


@pytest.mark.usefixtures("dlc")
def test_varied_images_keep_labels_on_the_rat(tmp_path):
    """A bright dot marks the first point; its label has to follow it."""
    pytest.importorskip("torch")
    from deeplabcut.pose_estimation_pytorch.utils import fix_seeds

    settings = build_config(tmp_path, epochs=1, seed=0, weights=None)["data"]["train"]
    plain = {"motion_blur": False, "gaussian_noise": None, "normalize_images": False}
    transform = varied_transform({**settings, **plain})
    fix_seeds(0)
    image = np.zeros((300, 400, 3), np.uint8)
    image[95:106, 145:156] = 255
    points = [(150, 100, 2), (np.nan, np.nan, 0), (-1, -1, -1)]
    widths, places = set(), set()
    for _ in range(60):
        out = transform(
            image=image,
            keypoints=points,
            class_labels=["a", "b", "c"],
            bboxes=[[120, 70, 60, 60]],
            bbox_labels=[0],
        )
        x, y, state = out["keypoints"][0]
        red = out["image"][..., 0]
        rows, columns = np.nonzero(red > red.max() / 2)
        assert (columns.mean(), rows.mean()) == pytest.approx((x, y), abs=2)
        assert [p[2] for p in out["keypoints"]] == [2, 0, -1]
        widths.add(round(out["bboxes"][0][2]))
        places.add((x > out["image"].shape[1] / 2, y > out["image"].shape[0] / 2))
    assert min(widths) < 55 < 65 < max(widths)  # zoom
    assert len(places) == 4  # the dot visits every quarter, so every heading


@pytest.mark.usefixtures("dlc")
def test_varied_finder_images_keep_the_box_on_the_rat(tmp_path):
    """A bright square stands for the rat; its box has to follow it at every size."""
    pytest.importorskip("torch")
    from deeplabcut.pose_estimation_pytorch.utils import fix_seeds

    config = build_config(tmp_path, epochs=1, seed=0, weights=None)
    settings = config["detector"]["data"]["train"]
    plain = {"normalize_images": False}
    transform = varied_finder_transform({**settings, **plain})
    fix_seeds(0)
    image = np.zeros((300, 400, 3), np.uint8)
    image[130:171, 180:221] = 255  # in the middle, so that no zoom pushes it out
    widths, shapes = set(), set()
    for _ in range(80):
        out = transform(
            image=image,
            keypoints=[(200, 150, 2)],
            class_labels=["a"],
            bboxes=[[180, 130, 40, 40]],
            bbox_labels=[0],
        )
        (x, y, width, height), red = out["bboxes"][0], out["image"][..., 0]
        rows, columns = np.nonzero(red > red.max() / 2)
        assert (columns.mean(), rows.mean()) == pytest.approx(
            (x + width / 2, y + height / 2), abs=2
        )
        # the box holds the whole square and little else, even when turned
        assert np.ptp(columns) <= width + 2 and np.ptp(rows) <= height + 2
        assert width * height < 2.2 * (np.ptp(columns) + 1) * (np.ptp(rows) + 1)
        widths.add(round(np.sqrt(len(rows))))  # the side of the square as drawn
        shapes.add(out["image"].shape[:2])
    assert min(widths) < 30 < 52 < max(widths)  # shrunk and enlarged in the image
    assert shapes <= {(300, 400), (400, 300)}  # the image itself keeps its size


@pytest.mark.usefixtures("dlc")
def test_varied_whole_images_keep_labels_and_sides(tmp_path):
    """Three bright dots are a nose and two hips; each label has to stay on its dot."""
    pytest.importorskip("torch")
    from deeplabcut.pose_estimation_pytorch.utils import fix_seeds

    config = build_config(tmp_path, epochs=1, seed=0, weights=None, whole_frame=True)
    settings = config["data"]["train"]
    plain = {"motion_blur": False, "gaussian_noise": None, "normalize_images": False}
    transform = varied_whole_transform({**settings, **plain, "hflip": mirror_images()})
    fix_seeds(0)
    image = np.zeros((600, 800, 3), np.uint8)
    dots = {"nose": (400, 250), "hindJointL": (370, 350), "hindJointR": (430, 350)}
    for x, y in dots.values():
        image[y - 8 : y + 9, x - 8 : x + 9] = 255
    points = [(*dots[k], 2) if k in dots else (-1, -1, -1) for k in KEYPOINTS]
    headings, seen = set(), 0
    for _ in range(80):
        out = transform(
            image=image,
            keypoints=points,
            class_labels=list(KEYPOINTS),
            bboxes=[[350, 230, 100, 140]],
            bbox_labels=[0],
        )
        height, width = out["image"].shape[:2]
        assert height % 32 == width % 32 == 0
        found = dict(zip(KEYPOINTS, out["keypoints"], strict=True))
        nose, left, right = places = [np.array(found[k][:2]) for k in dots]
        if not all((p >= 0).all() and (p < (width, height)).all() for p in places):
            continue  # the picture is a part of the whole image
        for x, y in places:
            assert out["image"][int(y), int(x), 0] > out["image"].max() / 2
        ahead = nose - (left + right) / 2
        side = right - left
        assert ahead[0] * side[1] - ahead[1] * side[0] > 0  # the right hip is right
        seen += 1
        headings.add(round(np.degrees(np.arctan2(*ahead)) / 90) % 4)
    assert headings == {0, 1, 2, 3}
    assert seen > 40
