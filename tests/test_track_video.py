"""Frames, boxes and points stay together through a whole video."""

from types import SimpleNamespace

import deeplabcut.pose_estimation_pytorch as dlc
import numpy as np
from conftest import write_film
from deeplabcut.pose_estimation_pytorch import config as dlc_config

from rat_pose import predict


def numbered_video(video, n):
    """A film of n even frames, each 20 grey levels brighter than the one before."""
    level = 20 * np.arange(n, dtype=np.uint8)[:, None, None, None]
    return write_film(video, np.broadcast_to(level, (n, 48, 64, 3)))


def test_each_frame_keeps_its_own_box_and_number(tmp_path, monkeypatch):
    n = 12
    video = numbered_video(tmp_path / "v.mp4", n)
    settings = {
        "metadata": {"bodyparts": ["greenLED", "redLED"]},
        "model": {"backbone": {"type": "HRNet"}},
        "detector": {"model": {}, "inference": {"multithreading": {"enabled": True}}},
        "inference": {"multithreading": {"enabled": True}},
    }
    monkeypatch.setattr(
        dlc_config.PoseConfig, "from_any", staticmethod(lambda c: settings)
    )
    seen = {}

    class Finder:
        def inference(self, images):
            # the brightness says which frame it is
            return [
                {
                    "bboxes": np.array([[10.0 * round(f.mean() / 20), 0, 20, 20]]),
                    "bbox_scores": np.array([0.9]),
                }
                for f in images
            ]

    def finder_runner(**kw):
        seen["boxes"] = kw["max_individuals"]
        return Finder()

    def video_inference(film, pose_runner):
        return [
            {
                "bodyparts": np.array(
                    [[[ctx["bboxes"][0, 0], frame.mean() / 20, 0.9]] * 2]
                ),
                "bboxes": ctx["bboxes"],
                "bbox_scores": ctx["bbox_scores"],
            }
            for frame, ctx in film
        ]

    monkeypatch.setattr(dlc, "get_pose_inference_runner", lambda **kw: object())
    monkeypatch.setattr(dlc, "get_detector_inference_runner", finder_runner)
    monkeypatch.setattr(dlc, "video_inference", video_inference)
    table = predict.track_video(
        video, tmp_path / "c.yaml", tmp_path / "p.pt", tmp_path / "f.pt", "cpu", 4
    )
    first = table[table.keypoint == "redLED_C"].set_index("image_id")
    assert first.index.tolist() == list(range(n))
    np.testing.assert_allclose(first.y, np.arange(n), atol=0.1)  # frame i is row i
    np.testing.assert_allclose(first.box_x, 10.0 * np.arange(n))  # with its own box
    assert seen["boxes"] == predict.BOXES
    assert not settings["inference"]["multithreading"]["enabled"]
    assert not settings["detector"]["inference"]["multithreading"]["enabled"]


def test_the_margin_leaves_the_points_where_they_are():
    from albumentations import BboxParams, Compose, KeypointParams, PadIfNeeded
    from deeplabcut.pose_estimation_pytorch.data import preprocessor as pre

    pad = PadIfNeeded(None, None, 32, 32, position="top_left")
    transform = Compose(
        [pad],
        keypoint_params=KeypointParams("xy", label_fields=["class_labels"]),
        bbox_params=BboxParams("coco", label_fields=["bbox_labels"]),
    )
    runner = SimpleNamespace(
        preprocessor=pre.build_bottom_up_preprocessor("RGB", transform)
    )
    predict.add_margin(runner)
    image = np.zeros((50, 70, 3), np.uint8)
    image[0, 66] = 255  # a light on the picture's edge
    seen, context = runner.preprocessor(image, {})
    y, x = np.argwhere(seen[0, 0].numpy() == 255)[0]
    assert y == predict.MARGIN
    at = np.array([x, y]) * context["scales"] + context["offsets"]
    np.testing.assert_allclose(at, [66, 0])


def test_a_whole_image_model_tracks_without_boxes(tmp_path, monkeypatch):
    n = 12
    video = numbered_video(tmp_path / "v.mp4", n)
    settings = {
        "metadata": {"bodyparts": ["greenLED", "redLED"]},
        "detector": None,
        "inference": {"multithreading": {"enabled": True}},
        "data": {"inference": {"auto_padding": {"pad_width_divisor": 32}}},
    }
    monkeypatch.setattr(
        dlc_config.PoseConfig, "from_any", staticmethod(lambda c: settings)
    )

    def video_inference(film, pose_runner):
        points = [np.array([[[5.0, f.mean() / 20, 0.9]] * 2]) for f in film]
        points[3] = np.empty((0, 2, 3))  # no rat in this frame
        return [{"bodyparts": p} for p in points]

    runner = SimpleNamespace(preprocessor=SimpleNamespace(components=[None]))
    monkeypatch.setattr(dlc, "get_pose_inference_runner", lambda **kw: runner)
    monkeypatch.setattr(dlc, "video_inference", video_inference)
    table = predict.track_whole(
        video, tmp_path / "c.yaml", tmp_path / "p.pt", "cpu", batch_size=4
    )
    first = table[table.keypoint == "redLED_C"].set_index("image_id")
    assert first.index.tolist() == list(range(n))
    seen = np.arange(n, dtype=float)
    seen[3] = np.nan
    np.testing.assert_allclose(first.y, seen, atol=0.1)
    assert first.confidence[3] == 0
    assert first.box_x.isna().all()
    assert not settings["inference"]["multithreading"]["enabled"]
    # DeepLabCut's own choice is a random place, which shakes the points
    padding = settings["data"]["inference"]["auto_padding"]
    assert padding == {"pad_width_divisor": 32, "position": "top_left"}


def test_the_box_follows_the_rat_and_not_the_best_score(tmp_path, monkeypatch):
    """A pump that looks more like a rat for one frame does not take the box."""
    n, rat, pump = 6, [0.0, 0, 20, 20], [40.0, 20, 20, 20]
    boxes = [{"bboxes": np.array([rat, pump]), "bbox_scores": np.array([0.9, 0.2])}] * n
    boxes[2] = {"bboxes": np.array([pump, rat]), "bbox_scores": np.array([0.8, 0.3])}
    finder = SimpleNamespace(inference=lambda images: boxes)
    settings = {
        "metadata": {"bodyparts": ["greenLED"]},
        "model": {"backbone": {"type": "HRNet"}},
    }
    monkeypatch.setattr(predict, "open_runners", lambda *a: (None, finder, settings))

    def video_inference(film, pose_runner):
        return [{"bodyparts": np.ones((1, 1, 3)), **context} for _, context in film]

    monkeypatch.setattr(dlc, "video_inference", video_inference)
    video = numbered_video(tmp_path / "v.mp4", n)
    parts = tmp_path / "c.yaml", tmp_path / "p.pt", tmp_path / "f.pt"
    table = predict.track_video(video, *parts, "cpu", 1)
    assert table.box_x.tolist() == [0.0] * n
