"""The short film by which people judge a model."""

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import FPS, doubts_of, write_film

from rat_pose.clip import choose_moments, write_clip

pytest.importorskip("tables")


def test_moments_start_with_the_worst():
    doubts = doubts_of(
        ("tailBase", 500, 560, "missing"),
        ("redLED_C", 520, 560, "missing"),
        ("tailBase", 2000, 2050, "filled"),
        ("nose", 1000, 1300, "missing"),  # not a main point
    )
    moments = choose_moments(doubts, 3000, 100)
    assert moments["most doubtful"] <= 500 and moments["most doubtful"] + 100 > 560
    second = moments["second most doubtful"]
    assert second <= 2000 and second + 100 > 2050
    assert choose_moments(doubts_of(), 50, 100) == {"whole video": 0}


def test_the_clip_shows_each_point_on_its_own_frame(tmp_path):
    """People judge a model by this film."""
    n, side = 60, 720
    frames = np.zeros((n, 240, 320, 3), np.uint8)
    for f in range(n):
        frames[f, 100:110, 4 * f + 20 : 4 * f + 30] = 255  # a white square moves
    video = write_film(tmp_path / "v.mp4", frames)
    rows = [(f, "greenLED", 4.0 * f + 25, 105.0) for f in range(n)]
    table = pd.DataFrame(rows, columns=["image_id", "keypoint", "x", "y"])
    moments = {"a": 30, "b": 5}
    write_clip(tmp_path / "c.mp4", video, table, moments, length=10, fps=FPS, body=60)
    film = cv2.VideoCapture(str(tmp_path / "c.mp4"))
    for f in [*range(5, 15), *range(30, 40)]:
        image = film.read()[1].astype(int)[: side - 40]  # without the caption
        green = (image[..., 1] > 150) & (image[..., 0] < 90) & (image[..., 2] < 90)
        white = image.min(axis=2) > 170
        there = (4 * f + 25) * side / 320, 105 * side / 320
        dot = np.argwhere(green[:, :side]).mean(axis=0)[::-1]
        square = np.argwhere(white[:, :side])
        assert dot == pytest.approx(there, abs=4)
        assert square[:, 1].min() - 5 < dot[0] < square[:, 1].max() + 5
        ring, close = np.argwhere(green[:, side:]), np.argwhere(white[:, side:])
        middle = (close.min(axis=0) + close.max(axis=0)) / 2
        # a circle of 7 pixels around the middle of the square, and its name beside it
        assert ring.min(axis=0) == pytest.approx(middle - 7, abs=4)


def test_clip_has_every_frame(tracked, tmp_path):
    video, _, table, _ = tracked
    out = tmp_path / "clip.mp4"
    write_clip(out, video, table, {"a": 10, "b": 100}, length=20, fps=FPS, body=60)
    film = cv2.VideoCapture(str(out))
    assert int(film.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
