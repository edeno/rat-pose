"""New versions of a model, with trainings that only take notes."""

import json
import shutil
import subprocess

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from conftest import ONE_CSV, save_shared, save_tracks

from rat_pose import labelling, teaching
from rat_pose.keypoints import KEYPOINTS
from rat_pose.scene import load_with_scene

pytest.importorskip("tables")


def test_labelled_frames_get_the_empty_scene_of_their_recording(
    tracked, tmp_path, monkeypatch
):
    monkeypatch.setattr(labelling, "APART_SECONDS", 1)
    video, size, _, summary = tracked
    raw = tmp_path / "raw" / f"{video.stem}.h264"  # cannot be rewound
    raw.parent.mkdir()
    command = f"ffmpeg -v error -i {video} -c copy {raw}"
    subprocess.run(command.split(), check=True)
    labelling.pick_frames([summary], tmp_path / "p", 2)
    images, _ = labelling.read_labels([tmp_path / "p"], "ratX", checked=True)
    settings = tmp_path / "p/config.yaml"
    for number, film in enumerate((video, raw)):
        settings.write_text(yaml.safe_dump({"video_sets": {str(film): {}}}))
        (folder := tmp_path / f"work{number}").mkdir()
        shown, unknown = teaching.add_empty_scene(images, folder)
        assert unknown == 0
        assert list(folder.glob("*.mp4")) == []
        assert shown.image_id.tolist() == images.image_id.tolist()
        for plain, path in zip(images.path, shown.path, strict=True):
            picture = load_with_scene(path, "BGR")
            np.testing.assert_array_equal(picture[..., :3], cv2.imread(plain))
            # the video gets steadily brighter, so no typical picture fits exactly
            assert picture[..., 3].any()
    settings.write_text(yaml.safe_dump({"video_sets": {"/gone/other.mp4": {}}}))
    with pytest.raises(ValueError, match="video_sets"):
        teaching.add_empty_scene(images, tmp_path / "work0")


def test_a_half_copied_picture_is_named(tracked, tmp_path):
    """Its size can still be read, so it passes as a labelled frame."""
    labelling.pick_frames([tracked[-1]], tmp_path / "p", 1)
    (picture,) = tmp_path.glob("p/labeled-data/*/*.png")
    data = picture.read_bytes()
    picture.write_bytes(data[: len(data) // 2])
    images, _ = labelling.read_labels([tmp_path / "p"], "ratX", checked=True)
    with pytest.raises(ValueError, match=f"{picture} cannot be read"):
        teaching.add_empty_scene(images, tmp_path)


def test_a_scene_model_is_adapted_with_scene_pictures_for_the_pose_alone(
    projects, taught, tmp_path
):
    """The released models look at the empty scene."""
    model = save_shared(tmp_path, scene=True)
    video = projects / "20230101_ratA_02_r1.mp4"
    command = "ffmpeg -v error -f lavfi -i testsrc=size=200x160:rate=30:duration=4"
    subprocess.run([*command.split(), "-pix_fmt", "yuv420p", video], check=True)
    settings = projects / "one/config.yaml"
    settings.write_text(yaml.safe_dump({"video_sets": {str(video): {}}}))
    new = teaching.adapt(model, [projects / "one"], "ratA", tmp_path / "m-2", "cpu")
    assert "frames_without_scene" in new.info
    assert taught["pose channels"] == {4} and taught["finder channels"] == {3}
    # the red light is blank in one of the two frames: that teaches "not there"
    red = [flat[KEYPOINTS.index("redLED_C")] for flat in taught["pose shown"]]
    assert {tuple(point) for point in red} == {(60, 50, 2), (0, 0, 0)}
    assert taught["pose boxes"][0] in taught["finder boxes"]  # room for the tail


def test_old_hips_and_retired_points_are_not_taught(projects, shared, taught, tmp_path):
    """A lab project's hips are on the flank unless somebody says otherwise."""
    csv = projects / ONE_CSV
    names = (
        csv.read_text().replace("redLED_C", "head").replace("greenLED", "hindJointL")
    )
    csv.write_text(names)
    one = [projects / "one"]
    left = labelling.outdated(labelling.read_labels(one, "ratA")[1])
    assert set(left.keypoint) == {"head", "hindJointL"}
    new = teaching.adapt(shared, one, "ratA", tmp_path / "m-2", "cpu")
    assert new.info["left_out"] == {"head": 1, "hindJointL": 2}
    assert taught["pose points"] == {"tailBase"}
    new = teaching.adapt(shared, one, "ratA", tmp_path / "m-3", "cpu", new_hips=True)
    assert new.info["left_out"] == {"head": 1}
    assert taught["pose points"] == {"tailBase", "hindJointL"}


def test_adapting_also_teaches_the_finder_unless_it_is_kept(
    projects, shared, taught, tmp_path
):
    new = teaching.adapt(shared, [projects / "one"], "ratA", tmp_path / "m-2", "cpu")
    assert new.pose.read_text() == "adapted pose"
    assert new.finder.read_text() == "adapted finder"
    assert len(taught["finder"]) == len(taught["pose"]) == 2
    assert new.info["settings"]["finder_steps"] == teaching.FINDER_STEPS
    assert new.info["finder_frames"] == 2

    kept = teaching.adapt(
        shared, [projects / "one"], "ratA", tmp_path / "m-3", "cpu", keep_finder=True
    )
    assert kept.pose.read_text() == "adapted pose"
    assert kept.finder.read_text() == "shared finder"
    assert kept.info["settings"]["finder_steps"] == 0
    assert kept.info["finder_frames"] == 0

    # a frame without its back end does not say how far the rat reaches
    csv = projects / ONE_CSV
    csv.write_text(csv.read_text().replace("80.0,80.0", ","))
    new = teaching.adapt(shared, [projects / "one"], "ratA", tmp_path / "m-4", "cpu")
    assert len(new.info["frames"]) == 2 and new.info["finder_frames"] == 1


def save_raw_track(summary, sure_frames, version):
    """Tracks of a rat 60 px long that the model is sure of in ``sure_frames``."""
    place = {"greenLED": (100, 120), "redLED_C": (110, 120), "tailBase": (105, 180)}
    place["tailTip"] = (105, 230)
    details = json.loads(summary.read_text())
    frames = np.arange(details["frames"])
    table = pd.concat(
        pd.DataFrame(
            {
                "image_id": frames,
                "keypoint": k,
                "x": float(x),
                "y": float(y),
                "confidence": np.where(np.isin(frames, sure_frames), 0.95, 0.2),
            }
        )
        for k, (x, y) in place.items()
    )
    save_tracks(table, str(summary).removesuffix("_summary.json") + ".h5")
    summary.write_text(json.dumps(details | {"version": version}))


def test_the_finder_learns_tracked_frames_in_which_the_model_is_sure_of_the_rat(
    tracked, shared, taught, tmp_path
):
    video, _, _, summary = tracked
    other = tmp_path / "20300102_ratX_02_r1.mp4"
    shutil.copyfile(video, other)
    second = tmp_path / "second_summary.json"
    second.write_text(
        json.dumps(json.loads(summary.read_text()) | {"video": str(other)})
    )
    save_raw_track(summary, range(100, 200), shared.version)
    save_raw_track(second, range(3), shared.version)
    both = [summary, second]
    new = teaching.teach_finder(shared, both, "ratX", tmp_path / "m-2", "cpu", n=11)
    assert new.pose.read_text() == "shared pose"
    assert new.finder.read_text() == "adapted finder"
    levels = sorted(taught["finder"].values())  # a frame is as bright as its number
    assert "pose" not in taught and len(levels) == 6 + 3  # 6 and 5 were asked for
    assert all(level < 3 for level in levels[:3])
    assert all(99 < level < 200 for level in levels[3:])
    for box in taught["finder boxes"]:  # 0.9 body lengths around LEDs and tail base
        assert box == pytest.approx([46, 66, 118, 168], abs=1)
    sure = {str(video): 100 / 240, str(other): 3 / 240}
    assert new.info["confirmed"] == pytest.approx(sure, abs=1e-3)
    assert len(new.info["frames"]) == 9 and new.info["animal"] == "ratX"
    assert new.info["settings"]["steps"] == 0
    assert new.info["settings"]["finder_steps"] == teaching.FINDER_STEPS
    assert new.info["parent"] == shared.version != new.version

    with pytest.raises(ValueError, match=f"tracked with {new.version}"):
        save_raw_track(second, range(3), new.version)
        teaching.teach_finder(shared, both, "ratX", tmp_path / "m-3", "cpu")
    for file in both:
        save_raw_track(file, [], shared.version)
    with pytest.raises(ValueError, match="sure of the rat in no frame"):
        teaching.teach_finder(shared, both, "ratX", tmp_path / "m-3", "cpu")
    assert not (tmp_path / "m-3").exists()


def test_the_finder_is_not_taught_one_video_as_two_or_two_as_one(
    tracked, shared, taught, tmp_path
):
    """Frames are told apart by file name, so two rats would share a box."""
    video, *_, summary = tracked
    save_raw_track(summary, range(100, 200), shared.version)
    twin = tmp_path / "day2" / video.name
    twin.parent.mkdir()
    shutil.copyfile(video, twin)
    other = tmp_path / "day2" / "out_summary.json"
    details = json.loads(summary.read_text())
    other.write_text(json.dumps(details | {"video": str(twin)}))
    save_raw_track(other, range(100, 200), shared.version)
    out = tmp_path / "m-2"
    with pytest.raises(ValueError, match="same file name: give only one"):
        teaching.teach_finder(shared, [summary, other], "ratX", out, "cpu")
    with pytest.raises(ValueError, match="given twice"):
        teaching.teach_finder(shared, [summary, summary], "ratX", out, "cpu")
    assert not taught and not out.exists()
