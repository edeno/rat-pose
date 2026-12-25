"""Sheets by which people check camera views and labels."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rat_pose.sheets import contact_sheet, video_sheets

LIME, MAGENTA = (0, 255, 0), (255, 0, 255)  # the green LED and the nose


@pytest.fixture
def frames(tmp_path):
    """Three grey frames of two videos, twice as wide as a tile, and their labels."""
    rows = [("v2", "c"), ("v1", "b"), ("v1", "a")]
    images = pd.DataFrame(rows, columns=["video", "image_id"])
    images["path"] = [str(tmp_path / f"{name}.png") for name in images.image_id]
    images = images.assign(width=592, height=400, environment="maze", view="top")
    images["source_projects"] = [["p"]] * len(images)
    for path in images.path:
        Image.new("RGB", (592, 400), (90, 90, 90)).save(path)
    points = pd.DataFrame(
        [
            ("a", "greenLED", 100.0, 200.0, "placed"),
            ("a", "nose", 300.0, 300.0, "hidden"),
            ("b", "greenLED", 400.0, 60.0, "placed"),
        ],
        columns=["image_id", "keypoint", "x", "y", "state"],
    )
    return images, points


def middle(sheet, color):
    """Middle of the pixels of this colour, as x and y."""
    return np.argwhere((np.asarray(sheet) == color).all(axis=2))[:, ::-1].mean(axis=0)


def test_placed_points_are_drawn_where_they_are_in_their_own_frame(frames):
    images, points = frames
    sheet = contact_sheet(images, points, columns=2, tile=300)
    assert sheet.size == (600, 632)
    # frames are drawn at half size, 14 pixels below the top of their tile
    first, second = (sheet.crop((0, 316, 300, 632)), sheet.crop((300, 0, 600, 316)))
    assert middle(first, LIME) == pytest.approx((50, 114), abs=1)  # frame a
    assert middle(second, LIME) == pytest.approx((200, 44), abs=1)  # frame b
    assert not (np.asarray(sheet.crop((0, 0, 300, 316))) == LIME).all(axis=2).any()
    assert not (np.asarray(sheet) == MAGENTA).all(axis=2).any()  # it is hidden


def test_each_video_is_shown_once_and_can_be_looked_up(frames, tmp_path):
    images, points = frames
    paths = video_sheets(images, points, tmp_path / "sheets", per_sheet=1)
    assert [path.name for path in paths] == ["videos_0000.png", "videos_0001.png"]
    index = pd.read_csv(tmp_path / "sheets" / "index.csv")
    assert index.title.tolist() == ["0 v1", "1 v2"]
    with Image.open(paths[0]) as sheet:  # frame a stands for the first video
        assert middle(sheet.convert("RGB"), LIME) == pytest.approx((50, 114), abs=1)
