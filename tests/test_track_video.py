"""Frames, boxes and points stay together through a whole video."""

import subprocess

import deeplabcut.pose_estimation_pytorch as dlc
import numpy as np
from deeplabcut.pose_estimation_pytorch import config as dlc_config

from rat_pose import predict


def test_each_frame_keeps_its_own_box_and_number(tmp_path, monkeypatch):
    n = 12
    video = tmp_path / "v.mp4"
    cmd = "ffmpeg -y -v error -f rawvideo -pix_fmt gray -s 64x48 -r 30 -i -"
    cmd += f" -c:v libx264 -qp 0 -pix_fmt yuv444p {video}"
    frames = (
        np.ones((n, 48, 64), np.uint8)
        * (20 * np.arange(n, dtype=np.uint8))[:, None, None]
    )
    subprocess.run(cmd.split(), input=frames.tobytes(), check=True)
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
