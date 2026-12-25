import numpy as np
import pandas as pd
import pytest

from rat_pose.coco import body_lengths, estimate_body_length, make_box, to_coco
from rat_pose.keypoints import KEYPOINTS
from rat_pose.train import mirror_images

GREEN, TAIL, NOSE = (KEYPOINTS.index(k) for k in ("greenLED", "tailBase", "nose"))


def tables(points):
    images = pd.DataFrame(
        {
            "image_id": ["i"],
            "path": ["i.png"],
            "width": [800],
            "height": [600],
            "animal": ["r1"],
            "environment": ["maze"],
        }
    )
    columns = ["image_id", "keypoint", "x", "y", "state"]
    return images, pd.DataFrame([("i", *p) for p in points], columns=columns)


PLACED = [
    ("greenLED", 350.0, 300.0, "placed"),
    ("redLED_C", 360.0, 300.0, "placed"),
    ("tailBase", 455.0, 300.0, "placed"),
]


def test_coco_flags():
    hidden = ("nose", np.nan, np.nan, "hidden")
    images, points = tables([*PLACED, hidden])
    coco = to_coco(images, points, {("r1", "maze", 800, 600): 100.0})
    flat = np.reshape(coco["annotations"][0]["keypoints"], (-1, 3))
    assert flat[GREEN].tolist() == [350, 300, 2]
    assert flat[NOSE].tolist() == [0, 0, 0]
    unlabelled = np.delete(
        flat, [GREEN, KEYPOINTS.index("redLED_C"), TAIL, NOSE], axis=0
    )
    assert (unlabelled == -1).all()
    assert coco["categories"][0]["keypoints"] == list(KEYPOINTS)


def test_coco_boxes_and_coordinates():
    images, points = tables(PLACED)
    # the second length belongs to another image size and must not be used
    lengths = {("r1", "maze", 800, 600): 100.0, ("r1", "maze", 600, 800): 10.0}
    whole = to_coco(images, points, lengths)["annotations"][0]
    assert whole["bbox"] == [315, 265, 175, 70]
    flat = np.reshape(whole["keypoints"], (-1, 3))
    for name, x, y, _ in PLACED:
        assert flat[KEYPOINTS.index(name)].tolist() == [x, y, 2]
    head = to_coco(images, points[:2], lengths)["annotations"][0]
    assert head["bbox"] == [245, 190, 220, 220]


def test_box_with_room_for_the_tail_ignores_tail_labels():
    """The box must not depend on whether somebody labelled the tail."""
    lengths = {("r1", "maze", 800, 600): 100.0}
    tail = ("tailTip", 520.0, 320.0, "placed")
    boxes = {}
    for room in (False, True):
        for name, points in {"without": PLACED, "with": [*PLACED, tail]}.items():
            coco = to_coco(*tables(points), lengths, tail_room=room)
            boxes[room, name] = coco["annotations"][0]["bbox"]
    assert boxes[False, "with"] != boxes[False, "without"]
    assert boxes[True, "with"] == boxes[True, "without"] == [260, 210, 285, 180]
    # with no other point on the body, the tail cannot say where the body is
    head_and_tail = tables([*PLACED[:2], tail])
    annotation = to_coco(*head_and_tail, lengths, tail_room=True)["annotations"][0]
    assert annotation["box_source"] == "head_only"


def test_filled_points_are_taught_inside_the_box_and_never_move_it():
    lengths = {("r1", "maze", 800, 600): 100.0}
    images, points = tables(PLACED)
    filled = pd.DataFrame(
        [
            ("i", "nose", 340.0, 300.0),  # inside the box
            ("i", "tailTip", 700.0, 300.0),  # outside it
            ("i", "greenLED", 400.0, 280.0),  # a person labelled this one
            ("other", "nose", 340.0, 300.0),
        ],
        columns=["image_id", "keypoint", "x", "y"],
    )
    plain = to_coco(images, points, lengths)["annotations"][0]
    with_filled = to_coco(images, points, lengths, filled=filled)["annotations"][0]
    assert with_filled["bbox"] == plain["bbox"] == [315, 265, 175, 70]
    flat = np.reshape(with_filled["keypoints"], (-1, 3))
    assert flat[NOSE].tolist() == [340, 300, 2]
    assert flat[KEYPOINTS.index("tailTip")].tolist() == [-1, -1, -1]
    assert flat[GREEN].tolist() == [350, 300, 2]
    changed = np.flatnonzero((flat != np.reshape(plain["keypoints"], (-1, 3))).any(1))
    assert changed.tolist() == [NOSE]


def test_untaught_points_still_place_the_box_and_keep_the_frame():
    lengths = {("r1", "maze", 800, 600): 100.0}
    hidden = ("nose", np.nan, np.nan, "hidden")
    images, points = tables([*PLACED, ("back", 400.0, 320.0, "placed"), hidden])
    pairs = [("i", "back"), ("i", "tailBase"), ("other", "greenLED")]
    untaught = pd.DataFrame(pairs, columns=["image_id", "keypoint"])
    plain = to_coco(images, points, lengths)["annotations"][0]
    made = to_coco(images, points, lengths, untaught=untaught)["annotations"][0]
    assert made["bbox"] == plain["bbox"]
    flat = np.reshape(made["keypoints"], (-1, 3))
    assert flat[KEYPOINTS.index("back")].tolist() == [-1, -1, -1]
    assert flat[TAIL].tolist() == [-1, -1, -1]
    assert flat[GREEN].tolist() == [350, 300, 2]
    assert flat[NOSE].tolist() == [0, 0, 0]
    # without a taught point left, only the hidden ones say anything
    images, points = tables([("back", 400.0, 320.0, "placed"), hidden])
    only = to_coco(images, points, lengths, untaught=untaught)["annotations"]
    flat = np.reshape(only[0]["keypoints"], (-1, 3))
    assert (flat[:, 2] == 2).sum() == 0 and flat[NOSE, 2] == 0


def test_body_length_is_led_midpoint_to_tail_base():
    images, points = tables(PLACED)
    assert body_lengths(images, points) == {("r1", "maze", 800, 600): 100.0}


def test_body_length_is_the_stretched_out_length():
    """Curled-up frames must not shrink the rat."""
    image, points = tables(PLACED)
    images, labels = [], []
    for i, shrink in enumerate([1.0] * 4 + [0.4] * 6):
        images.append(image.assign(image_id=str(i)))
        labels.append(points.assign(image_id=str(i), x=355 + (points.x - 355) * shrink))
    lengths = body_lengths(pd.concat(images), pd.concat(labels))
    assert lengths["r1", "maze", 800, 600] == pytest.approx(100)


def test_body_length_is_kept_apart_for_each_zoom():
    """A rat filmed close up and far away has two lengths, not their average."""
    near, points = tables(PLACED)
    far = near.assign(image_id="j", width=400, height=300)
    half = points.assign(image_id="j", x=points.x / 2, y=points.y / 2)
    images = pd.concat([near, far], ignore_index=True)
    lengths = body_lengths(images, pd.concat([points, half], ignore_index=True))
    assert lengths == {("r1", "maze", 800, 600): 100, ("r1", "maze", 400, 300): 50}


def test_estimated_body_length_prefers_the_closest_match():
    lengths = {
        ("r1", "maze", 800, 600): 100.0,
        ("r2", "maze", 800, 600): 110.0,
        ("r2", "maze", 400, 300): 50.0,
    }
    size = (800, 600)
    assert estimate_body_length(lengths, "r1", "maze", size) == 100
    assert estimate_body_length(lengths, "r9", "maze", size) == 105  # same camera
    assert estimate_body_length(lengths, "r9", "maze", (999, 9)) == 100  # same rig
    assert estimate_body_length(lengths, "r9", None, (1000, 10)) == 130  # typical
    assert estimate_body_length(lengths, "toby", "hexmaze", size) == 135  # by eye


def test_boxes():
    size = (800, 600)
    xy = np.array([[350, 300], [455, 300]])
    assert make_box(xy, size, 100, head_only=False) == [315, 265, 175, 70]
    # only the head is labelled: a square big enough for a rat facing any way
    assert make_box(xy[:1], size, 100, head_only=True) == [240, 190, 220, 220]
    # more room grows both kinds by the same amount on each side
    assert make_box(xy, size, 100, head_only=False, margin=0.5) == [300, 250, 205, 100]
    roomy_head = make_box(xy[:1], size, 100, head_only=True, margin=0.5)
    assert roomy_head == [225, 175, 250, 250]
    # clipped at the image edge
    assert make_box(np.array([[10, 10]]), size, 100, head_only=True) == [0, 0, 120, 120]


@pytest.fixture
def dlc_dataset():
    """Build DeepLabCut's own crop-based training dataset from our COCO export."""
    pytest.importorskip("deeplabcut")
    from deeplabcut.pose_estimation_pytorch.data.dataset import (
        PoseDataset,
        PoseDatasetParameters,
    )
    from deeplabcut.pose_estimation_pytorch.data.transforms import build_transforms
    from deeplabcut.pose_estimation_pytorch.task import Task

    def build(tmp_path, points, augmentation):
        from PIL import Image

        images, points = tables(points)
        path = tmp_path / "i.png"
        Image.new("RGB", (800, 600)).save(path)
        coco = to_coco(images.assign(path=str(path)), points, {("r1", "maze"): 100.0})
        for a in coco["annotations"]:
            a["keypoints"] = np.array(a["keypoints"], float)
            a["bbox"] = np.array(a["bbox"], float)
            a["individual"] = "individual0"
        return PoseDataset(
            images=coco["images"],
            annotations=coco["annotations"],
            parameters=PoseDatasetParameters(
                bodyparts=list(KEYPOINTS),
                unique_bpts=[],
                individuals=["individual0"],
                top_down_crop_size=(256, 256),
                top_down_crop_margin=0,
            ),
            transform=build_transforms({**augmentation, "normalize_images": True}),
            mode="train",
            task=Task.TOP_DOWN,
        )

    return build


def test_training_target(tmp_path, dlc_dataset):
    import torch
    from deeplabcut.pose_estimation_pytorch.models.target_generators import (
        heatmap_targets,
    )

    dataset = dlc_dataset(tmp_path, [*PLACED, ("nose", np.nan, np.nan, "hidden")], {})
    keypoints = np.asarray(dataset[0]["annotations"]["keypoints"])
    generator = heatmap_targets.HeatmapGaussianGenerator(
        num_heatmaps=len(KEYPOINTS),
        pos_dist_thresh=17,
        heatmap_mode="KEYPOINT",
        gradient_masking=False,
        generate_locref=False,
        locref_std=7.2801,
    )
    output = {"heatmap": torch.zeros(1, len(KEYPOINTS), 64, 64)}
    labels = {"keypoints": torch.tensor(keypoints[None]).float()}
    heatmap = generator(4, output, labels)["heatmap"]
    peak = heatmap["target"][0].amax(dim=(1, 2))
    weight = heatmap["weights"][0].amin(dim=(1, 2))
    assert peak[GREEN] > 0.9 and weight[GREEN] == 1
    assert peak[NOSE] == 0 and weight[NOSE] == 1
    ear = KEYPOINTS.index("earL")
    assert peak[ear] == 0 and weight[ear] == 0


def test_mirrored_images_swap_left_and_right(tmp_path, dlc_dataset):
    placed = [("greenLED", 390.0), ("redLED_C", 410.0), ("tailBase", 400.0)]
    hips = [("hindJointL", 360.0), ("hindJointR", 450.0), ("earL", 370.0)]
    points = [(name, x, 300.0, "placed") for name, x in placed + hips]
    points.append(("earR", np.nan, np.nan, "hidden"))

    def keypoints(changes):
        item = dlc_dataset(tmp_path, points, changes)[0]
        found = np.asarray(item["annotations"]["keypoints"])[0]
        return dict(zip(KEYPOINTS, found, strict=True))

    plain = keypoints({})
    mirrored = keypoints({"hflip": mirror_images() | {"p": 1.0}})
    names = {k: k for k in KEYPOINTS}
    names |= {"hindJointL": "hindJointR", "hindJointR": "hindJointL"}
    names |= {"earL": "earR", "earR": "earL"}
    for name in ("greenLED", "redLED_C", "tailBase", "hindJointL", "hindJointR"):
        assert mirrored[name][0] == pytest.approx(255 - plain[names[name]][0], abs=2)
        assert mirrored[name][1] == pytest.approx(plain[names[name]][1], abs=1)
    states = {name: mirrored[name][2] for name in KEYPOINTS}
    assert states == {name: plain[names[name]][2] for name in KEYPOINTS}
    assert states["earR"] == 2 and states["earL"] != 2
