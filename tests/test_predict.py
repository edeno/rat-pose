import subprocess

import numpy as np
import pytest

from rat_pose.keypoints import KEYPOINTS
from rat_pose.predict import count_frames, model_points, open_video, to_table


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "whole.mp4"
    make = "ffmpeg -y -v error -f lavfi -i testsrc=size=320x240:rate=30:duration=8"
    make += f" -pix_fmt yuv420p -c:v libx264 -g 60 {path}"
    subprocess.run(make.split(), check=True)
    return path


def test_video_is_read_the_same_twice_without_rewinding(video):
    reader = open_video(video)
    reader.set_to_frame = None  # what DeepLabCut uses to rewind
    once, twice = list(reader), list(reader)
    assert len(once) == len(twice) == 240
    assert all(np.array_equal(a, b) for a, b in zip(once, twice, strict=True))


def test_frames_are_counted_and_must_match(video):
    assert count_frames(video) == 240
    data = video.read_bytes()
    broken = video.with_name("broken.mp4")
    subprocess.run(
        f"ffmpeg -y -v error -i {video} -c copy -movflags faststart {broken}".split(),
        check=True,
    )
    broken.write_bytes(broken.read_bytes()[: len(data) // 2])
    with pytest.raises(ValueError, match="should have 240 frames"):
        count_frames(broken)


def test_every_image_gets_every_keypoint():
    found = {
        "bodyparts": np.array([[[10, 20, 0.9], [-1, -1, -1]]]),
        "bboxes": np.array([[1, 2, 30, 40]]),
        "bbox_scores": np.array([0.8]),
    }
    nothing = {
        # DeepLabCut pads with -1 when it finds no animal
        "bodyparts": np.full((1, 2, 3), -1.0),
        "bboxes": np.full((1, 4), -1.0),
        "bbox_scores": np.array([-1.0]),
    }
    output = {"a.png": found, "b.png": nothing}
    table = to_table(output, {"a.png": "a", "b.png": "b"}, ["nose", "earL"], "m")
    assert table.image_id.tolist() == ["a", "a", "b", "b"]
    assert table.confidence.tolist() == [0.9, 0, 0, 0]
    assert table.loc[0, ["x", "y", "box_x", "box_h", "box_score"]].tolist() == [
        *(10, 20, 1, 40, 0.8)
    ]
    assert table.box_x.isna().tolist() == [False, False, True, True]
    assert table.x.isna().tolist() == [False, True, True, True]


def test_one_box_per_frame_is_kept_for_the_pose_model():
    import numpy as np

    from rat_pose.predict import follow_rat

    rat, thing = [0.0, 0, 100, 100], [900.0, 900, 100, 100]
    usual = {"bboxes": np.array([rat, thing]), "bbox_scores": np.array([0.9, 0.2])}
    slip = {"bboxes": np.array([thing, rat]), "bbox_scores": np.array([0.8, 0.3])}
    empty = {"bboxes": np.empty((0, 4)), "bbox_scores": np.empty(0)}
    kept = follow_rat([usual, usual, slip, empty, usual, usual])
    assert [len(frame["bboxes"]) for frame in kept] == [1] * 6  # the gap is filled
    assert all((frame["bboxes"] == rat).all() for frame in kept)
    assert kept[3]["bbox_scores"].tolist() == [0]
    assert len(follow_rat([usual, empty])[1]["bboxes"]) == 0
    assert kept[2]["bbox_scores"].tolist() == [0.3]


def test_a_model_opens_without_the_labs_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("RAT_POSE_LAB", str(tmp_path / "none.yaml"))
    settings = {"metadata": {"bodyparts": list(KEYPOINTS)}}
    assert model_points(settings) == list(KEYPOINTS)


def test_names_of_an_older_model_are_translated_in_place():
    settings = {"metadata": {"bodyparts": ["tailBase", "redLED", "greenLED"]}}
    assert model_points(settings) == ["tailBase", "redLED_C", "greenLED"]
