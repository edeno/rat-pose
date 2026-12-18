import numpy as np
import pandas as pd
import pytest
import yaml

from rat_pose.keypoints import KEYPOINTS
from rat_pose.train import (
    balance,
    build_config,
    finder_images,
    hide_led_blanks,
    select_training,
    varied_transform,
)

NONE = pd.DataFrame({"image_id": [], "keypoint": []})  # no disputed points


def table(**columns):
    return pd.DataFrame(columns)


def test_only_training_images_are_selected():
    splits = ["train", "val", "test_new_rig", "test_new_animal", "excluded"]
    images = table(image_id=list("abcde"), split=splits)
    assert list(select_training(images).image_id) == ["a"]
    assert list(select_training(images, every_split=True).image_id) == list("abcd")


def coco_of(animals):
    """One annotated image per entry of ``animals``."""
    ids = range(1, len(animals) + 1)
    return {
        "images": [{"id": i, "file_name": f"{i}.png"} for i in ids],
        "annotations": [{"id": i, "image_id": i, "bbox": [0, 0, i, i]} for i in ids],
        "categories": [],
    }


def test_rare_animals_are_repeated_at_most_three_times():
    animals = ["rare"] + ["some"] * 4 + ["many"] * 9 + ["common"] * 9
    by_file = {f"{i}.png": a for i, a in enumerate(animals, start=1)}
    coco = balance(coco_of(animals), by_file)
    entries = pd.Series([by_file[i["file_name"]] for i in coco["images"]])
    # the median animal has 6.5 images
    assert entries.value_counts().to_dict() == {
        "rare": 3,
        "some": 8,
        "many": 9,
        "common": 9,
    }
    ids = [i["id"] for i in coco["images"]]
    assert len(set(ids)) == len(ids)
    files = {i["id"]: i["file_name"] for i in coco["images"]}
    for a in coco["annotations"]:
        assert files[a["image_id"]] == f"{a['bbox'][2]}.png"


def test_rats_with_many_images_lose_none():
    animals = ["many"] * 30 + ["few"] * 4 + ["fewer"] * 4
    by_file = {f"{i}.png": a for i, a in enumerate(animals, start=1)}
    coco = balance(coco_of(animals), by_file)
    entries = [by_file[i["file_name"]] for i in coco["images"]]
    assert entries.count("many") == 30


def test_our_own_frames_can_be_shown_more_often():
    animals = ["rare"] + ["common"] * 9 + ["many"] * 9
    by_file = {f"{i}.png": a for i, a in enumerate(animals, start=1)}
    coco = balance(coco_of(animals), by_file, {"1.png": 4, "2.png": 5})
    entries = pd.Series([i["file_name"] for i in coco["images"]]).value_counts()
    # the rare rat is already shown three times
    assert entries["1.png"] == 12
    assert entries["2.png"] == 5
    assert entries["3.png"] == 1


def test_the_rat_finder_learns_only_from_boxes_around_one_whole_rat():
    images = table(image_id=list("abc"), video=["v", "v", "20211128_ch65_1"])
    points = table(
        image_id=list("aabbc"),
        keypoint=["nose", "tailBase", "nose", "tailBase", "tailBase"],
        state=["placed", "placed", "placed", "hidden", "placed"],
    )
    assert finder_images(images, points).image_id.tolist() == ["a"]


def test_a_blank_beside_another_red_led_is_not_taught_as_absent():
    """People often label one of the red LEDs of a holder and leave the others."""
    images = table(image_id=list("abcd"), video="v")
    points = table(
        image_id=list("abcabc"), keypoint=["redLED_C"] * 3 + ["greenLED"] * 3
    )
    other = table(image_id=["d"], keypoint=["redLED_L"])
    points = pd.concat([points, other]).assign(x=1.0, y=1.0, state="placed")
    result = hide_led_blanks(images, points, NONE)
    hidden = result[result.state == "hidden"]
    assert hidden[["image_id", "keypoint"]].to_numpy().tolist() == [["d", "greenLED"]]


def test_disputed_leds_are_not_taught_as_absent():
    """Two people placed it, in different spots, so it can be seen."""
    images = table(image_id=list("abcd"), video="v")
    points = table(image_id=list("abc"), keypoint="redLED_C", x=1.0, y=1.0)
    points = points.assign(state="placed")
    assert (hide_led_blanks(images, points, NONE).state == "hidden").sum() == 1
    disputed = table(image_id=["d", "d"], keypoint=["redLED_C", "redLED_C"])
    assert (hide_led_blanks(images, points, disputed).state == "placed").all()


@pytest.mark.parametrize(("labelled", "hidden"), [(2, 0), (4, 6)])
def test_blanks_count_only_if_three_in_ten_frames_have_the_label(labelled, hidden):
    images = table(image_id=list("abcdefghij"), video="v")
    points = table(image_id=list("abcdefghij")[:labelled], keypoint="redLED_C")
    result = hide_led_blanks(images, points.assign(x=1.0, y=1.0, state="placed"), NONE)
    assert (result.state == "hidden").sum() == hidden


def test_led_blanks_are_hidden_only_where_that_led_is_usually_labelled():
    images = table(image_id=list("abcdefgh"), video=["v"] * 5 + ["w"] * 3)
    rows = [(i, "redLED_C") for i in "abcd"] + [(i, "greenLED") for i in "abcdefgh"]
    rows = [r for r in rows if r != ("e", "greenLED")] + [("e", "tailBase")]
    points = table(
        image_id=[r[0] for r in rows],
        keypoint=[r[1] for r in rows],
        x=1.0,
        y=1.0,
        state="placed",
    )
    result = hide_led_blanks(images, points, NONE)
    hidden = result[result.state == "hidden"]
    # both LEDs in e; nothing in w, whose red LED nobody labelled
    assert set(zip(hidden.image_id, hidden.keypoint, strict=True)) == {
        ("e", "redLED_C"),
        ("e", "greenLED"),
    }
    assert hidden[["x", "y"]].isna().all(axis=None)
    assert len(result) == len(points) + 2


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
