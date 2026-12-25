"""The scene channel: what it holds, how it is moved, and how the model takes it in."""

import random

import cv2
import numpy as np
import pytest
import torch
from conftest import write_film
from deeplabcut.pose_estimation_pytorch.models.backbones.hrnet import HRNet

from rat_pose.predict import open_video
from rat_pose.scene import (
    EmptyScene,
    HRNetWithScene,
    LoadWithScene,
    SceneTransform,
    load_with_scene,
    save_with_scene,
    scene_images,
    spread_frames,
)
from rat_pose.train import varied_transform


@pytest.fixture
def room():
    """20 frames of a textured room with a bright square that moves."""
    rng = np.random.default_rng(0)
    empty = rng.integers(40, 80, (60, 90, 3), dtype=np.uint8)
    frames = np.repeat(empty[None], 20, axis=0)
    for i, frame in enumerate(frames):
        frame[20:28, 4 * i : 4 * i + 8] = 250
    return empty, frames


def test_difference_shows_only_what_moves(room):
    _, frames = room
    difference = EmptyScene(frames).difference(frames[10])
    assert difference[20:28, 40:48].min() > 100
    difference[20:28, 40:48] = 0
    assert not difference.any()


def test_the_difference_is_exact():
    """Released models learned it as the distance from the median, rounded down."""
    rng = np.random.default_rng(1)
    for n in (59, 60):  # with an even number, medians can end in a half
        frames = rng.integers(0, 256, (n, 60, 90, 3), dtype=np.uint8)
        frame = rng.integers(0, 256, (60, 90, 3), dtype=np.uint8)
        gap = np.abs(frame - np.median(frames, axis=0))
        expected = gap.max(axis=2).astype(np.uint8)
        difference = EmptyScene(frames).difference(frame)
        np.testing.assert_array_equal(difference, expected)


def test_each_light_has_its_own_empty_scene(room):
    _, frames = room
    dark = (frames // 4).astype(np.uint8)
    scene = EmptyScene(np.concatenate([frames, dark]))
    for same in (frames, dark):
        difference = scene.difference(same[3])
        assert difference[20:28, 12:20].min() > 25
        assert not difference[40:].any()


def test_unseen_light_gives_no_difference(room):
    _, frames = room
    mostly_dark = np.concatenate([(frames // 4).astype(np.uint8), frames[:3]])
    assert not EmptyScene(mostly_dark).difference(frames[0]).any()


def test_transform_moves_both_parts_alike_but_changes_only_colours():
    image = np.full((64, 64, 4), 100, np.uint8)
    image[..., 3] = 0
    image[10:20, 30:50] = 255
    settings = dict(affine=dict(p=1.0, rotation=30, scaling=[1, 1], translation=0))
    random.seed(0)
    transform = SceneTransform(varied_transform(settings))
    for _ in range(10):
        result = transform(
            image=image,
            keypoints=[(40, 15)],
            class_labels=["nose"],
            bboxes=[(30, 10, 20, 10)],
            bbox_labels=[0],
        )
        out = result["image"]
        assert out.shape == (64, 64, 4) and out.dtype == np.float32
        assert set(np.unique(out[..., 3])) <= {0.0, 4.0}
        x, y = (round(v) for v in result["keypoints"][0][:2])
        assert out[y, x, 3] == 4.0


def test_scene_can_be_forgotten():
    image = np.full((8, 8, 4), 100, np.uint8)

    def keep(image, mask):
        return {"image": image, "mask": mask}

    assert not SceneTransform(keep, forget=1.0)(image=image)["image"][..., 3].any()
    assert SceneTransform(keep)(image=image)["image"][..., 3].all()


def test_wider_network_starts_as_the_three_channel_one():
    usual, wider = HRNet(), HRNetWithScene()
    usual.eval()
    wider.eval()
    weights = usual.state_dict()
    wider.load_state_dict(weights)
    assert weights["model.conv1.weight"].shape[1] == 3  # the source is left alone
    image = torch.randn(1, 4, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(wider(image), usual(image[:, :3]))
    again = HRNetWithScene()
    again.load_state_dict(wider.state_dict())


def test_file_and_video_frame_are_prepared_alike(tmp_path, room):
    _, frames = room
    scene = EmptyScene(frames)
    bgr = cv2.cvtColor(frames[4], cv2.COLOR_RGB2BGR)
    file = tmp_path / "a.png"
    cv2.imwrite(str(file), np.dstack([bgr, scene.difference(frames[4])]))
    from_file, context = LoadWithScene()(str(file), {})
    loader = LoadWithScene(scene)
    from_video, _ = loader(frames[4], {})
    np.testing.assert_array_equal(from_file, from_video)
    assert context["image_size"] == (90, 60)
    assert loader.unknown == 0
    loader((frames[4] // 4).astype(np.uint8), {})  # a light that was never seen
    assert loader.unknown == 1


def test_saved_picture_has_the_difference_of_its_own_colours(tmp_path, room):
    _, frames = room
    scene = EmptyScene(frames)
    as_opencv_reads = frames[4][..., ::-1]
    assert save_with_scene({"a": as_opencv_reads}, tmp_path, scene) == 0
    picture = load_with_scene(tmp_path / "a.png")
    np.testing.assert_array_equal(picture[..., :3], frames[4])
    np.testing.assert_array_equal(picture[..., 3], scene.difference(frames[4]))
    dark = (as_opencv_reads // 4).astype(np.uint8)  # a light that was never seen
    assert save_with_scene({"b": dark}, tmp_path, scene) == 1


def test_plain_picture_is_refused(tmp_path, room):
    cv2.imwrite(str(tmp_path / "a.png"), room[0])
    with pytest.raises(ValueError, match="scene channel"):
        load_with_scene(tmp_path / "a.png")


def test_missing_copies_are_reported(tmp_path):
    import pandas as pd

    with pytest.raises(FileNotFoundError, match="1 missing"):
        scene_images(pd.DataFrame({"image_id": ["a"], "path": ["x"]}), tmp_path)


def test_unreadable_video_is_reported(tmp_path):
    with pytest.raises(ValueError, match="can be read"):
        spread_frames(tmp_path / "none.mp4")


def test_the_empty_scene_has_the_colours_of_the_frames(tmp_path):
    """Both must be read as RGB, or everything coloured would seem to move."""
    frames = np.zeros((70, 64, 64, 3), np.uint8)
    frames[...] = (200, 30, 90)  # blue, green, red
    video = write_film(tmp_path / "v.mp4", frames)
    seen = spread_frames(video)
    np.testing.assert_allclose(seen[0].mean((0, 1)), (90, 30, 200), atol=4)
    first = next(iter(open_video(video)))
    assert EmptyScene(seen).difference(first).max() <= 3


def test_the_scale_of_the_scene_channel():
    """Released models learned this scale."""
    image = np.zeros((8, 8, 4), np.uint8)
    image[..., 3] = 51

    def same(image, mask):
        return {"image": image, "mask": mask}

    shown = SceneTransform(same)(image=image)["image"]
    np.testing.assert_allclose(shown[..., 3], 4 * np.sqrt(0.2), rtol=1e-6)


def test_scene_frames_are_spread_over_the_whole_video(tracked):
    frames = spread_frames(tracked[0], 5)
    assert frames.mean(axis=(1, 2, 3)) == pytest.approx([0, 59, 119, 179, 239], abs=2)
