"""Round trip through Keypoint Draft, which is not among this project's packages.

Run with the ``KD`` address from docs/checking-labels.md:

    uv run --with "$KD" pytest tests/test_check_labels.py
"""

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("keypoint_draft")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import check_labels  # noqa: E402

from rat_pose.keypoints import KEYPOINTS  # noqa: E402

PLACED = {"state": "placed", "x": 100, "y": 200, "confidence": 0.8}
HIDDEN = {"state": "hidden", "confidence": 0.7}


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "frames"
    folder.mkdir()
    for name in ("000", "001"):
        Image.new("RGB", (800, 800)).save(folder / f"{name}.png")
    return folder


def write(path, second):
    frames = {"000": {"nose": PLACED, "redLED_C": HIDDEN}, "001": {"nose": second}}
    path.write_text(json.dumps({"frames": frames}))
    return path


def test_only_accepted_frames_are_read_back(folder, tmp_path):
    check_labels.load(folder, write(tmp_path / "draft.json", PLACED))
    check_labels.read(folder, tmp_path / "none.json")
    assert json.loads((tmp_path / "none.json").read_text()) == {"frames": {}}

    project = check_labels.Project(folder)
    first = next(f for f in project.state()["frames"] if f["name"] == "000.png")
    revision = project.frame(first["id"])["revision"]
    project.edit(first["id"], {"revision": revision, "reviewed": True})
    check_labels.read(folder, tmp_path / "checked.json")
    frames = json.loads((tmp_path / "checked.json").read_text())["frames"]
    assert list(frames) == ["000"]
    assert (frames["000"]["nose"]["x"], frames["000"]["nose"]["y"]) == (100, 200)
    assert frames["000"]["redLED_C"]["state"] == "hidden"


def test_the_guide_tells_where_each_point_goes():
    found = check_labels.definitions(check_labels.GUIDE.read_text())
    assert set(KEYPOINTS) - set(found) <= {"whiteLED", "spine3", "spine4", "spine5"}
    assert "haunch" in found["hindJointL"] and found["hindJointR"]


def test_a_bad_point_leaves_nothing_loaded(folder, tmp_path):
    bad = write(tmp_path / "bad.json", PLACED | {"x": 799.6})
    with pytest.raises(SystemExit, match="001"):
        check_labels.load(folder, bad)
    check_labels.load(folder, write(tmp_path / "good.json", PLACED))
