import numpy as np
import pandas as pd
import sleap_io as sio
from PIL import Image

from rat_pose.sleap.labels import fit_frames, to_labels

NAMES = ["greenLED", "redLED_C", "tailBase"]


def tables(tmp_path, frames):
    """``frames``: (image_id, video, {keypoint: (x, y) or "hidden"}) for each image."""
    images, points = [], []
    for image_id, video, labelled in frames:
        path = tmp_path / f"{image_id}.png"
        Image.new("RGB", (40, 30), (len(images), 0, 0)).save(path)
        images.append((image_id, str(path), 40, 30, video))
        for keypoint, where in labelled.items():
            hidden = isinstance(where, str)
            x, y = (np.nan, np.nan) if hidden else where
            points.append((image_id, keypoint, x, y, "hidden" if hidden else "placed"))
    return (
        pd.DataFrame(images, columns=["image_id", "path", "width", "height", "video"]),
        pd.DataFrame(points, columns=["image_id", "keypoint", "x", "y", "state"]),
    )


def test_a_frame_is_fit_when_no_point_is_left_unexplained(tmp_path):
    both = {"greenLED": (1, 2), "redLED_C": (3, 4), "tailBase": (20, 20)}
    images, points = tables(
        tmp_path,
        [
            ("all", "two_leds", both),
            ("led_hidden", "two_leds", both | {"greenLED": "hidden"}),
            ("no_tail_base", "two_leds", {"greenLED": (1, 2), "redLED_C": (3, 4)}),
            ("led_blank", "two_leds", {"redLED_C": (3, 4), "tailBase": (20, 20)}),
            ("one_led", "red_only", {"redLED_C": (3, 4), "tailBase": (20, 20)}),
            (
                "nothing_placed",
                "red_only",
                {"redLED_C": "hidden", "tailBase": "hidden"},
            ),
        ],
    )

    fit = fit_frames(images, points, NAMES)

    # a blank says nothing, except for an LED that no frame of the recording has
    assert fit.image_id.tolist() == ["all", "led_hidden", "one_led"]


def test_labels_hold_the_placed_points_and_call_the_rest_not_visible(tmp_path):
    images, points = tables(
        tmp_path,
        [
            ("b", "second", {"redLED_C": (3.5, 4.5), "tailBase": (20, 21)}),
            ("a", "first", {"greenLED": (1, 2), "redLED_C": "hidden", "nose": (9, 9)}),
            (
                "c",
                "first",
                {"greenLED": (5, 6), "redLED_C": (7, 8), "tailBase": (9, 10)},
            ),
        ],
    )

    labels = to_labels(images, points, NAMES)
    labels.save(str(tmp_path / "labels.slp"))
    labels = sio.load_slp(str(tmp_path / "labels.slp"))

    assert labels.skeleton.node_names == NAMES
    found = {}
    for frame in labels:
        (rat,) = frame.instances
        image_id = frame.video.filename[frame.frame_idx].split("/")[-1][:-4]
        found[image_id] = rat.numpy()
        # the frame is the image the labels came from
        assert frame.image[0, 0, 0] == images.image_id.tolist().index(image_id)
    nan = np.nan
    assert set(found) == {"a", "b", "c"}
    np.testing.assert_equal(found["a"], [[1, 2], [nan, nan], [nan, nan]])
    np.testing.assert_equal(found["b"], [[nan, nan], [3.5, 4.5], [20, 21]])
    np.testing.assert_equal(found["c"], [[5, 6], [7, 8], [9, 10]])


def test_empty_pictures_are_frames_marked_as_holding_no_rat(tmp_path):
    images, points = tables(tmp_path, [("a", "first", {"greenLED": (1, 2)})])
    empty, _ = tables(tmp_path, [("scene1", "v", {}), ("scene2", "v", {})])

    labels = to_labels(images, points, NAMES, empty=empty.path.tolist(), repeats=3)
    labels.save(str(tmp_path / "labels.slp"))
    labels = sio.load_slp(str(tmp_path / "labels.slp"))

    without = [frame for frame in labels if frame.is_negative]
    assert len(labels) == 7 and len(without) == 6
    assert all(not frame.instances for frame in without)
    shown = [frame.video.filename[frame.frame_idx].split("/")[-1] for frame in without]
    assert sorted(shown) == ["scene1.png"] * 3 + ["scene2.png"] * 3
    (labelled,) = [frame for frame in labels if not frame.is_negative]
    assert len(labelled.instances) == 1
