"""A small synthetic pair of DeepLabCut projects."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

VIDEO = "20230101_ratA_02_r1"


@pytest.fixture(autouse=True)
def _lab(tmp_path_factory, monkeypatch) -> None:
    """Settings of a made-up lab, so that no test depends on a real one."""
    settings = tmp_path_factory.mktemp("lab") / "lab.yaml"
    settings.write_text("projects: [/made/up]\nlabellers: {labeller1: ab12}\n")
    monkeypatch.setenv("RAT_POSE_LAB", str(settings))


def write_csv(path: Path, names, images, coords, *, split_index: bool) -> None:
    """Write a DeepLabCut label CSV. ``coords`` is (n_images, n_names, 2)."""
    pad = [""] * 2 if split_index else []
    rows = [
        ["scorer", *pad, *["tester"] * (2 * len(names))],
        ["bodyparts", *pad, *[n for n in names for _ in "xy"]],
        ["coords", *pad, *["x", "y"] * len(names)],
    ]
    for image, xy in zip(images, coords, strict=True):
        index = ["labeled-data", path.parent.name, image]
        values = ["" if np.isnan(v) else str(v) for v in np.ravel(xy)]
        rows.append([*(index if split_index else ["/".join(index)]), *values])
    path.write_text("\n".join(",".join(r) for r in rows) + "\n")


def write_image(path: Path, seed: int, size=(200, 160)) -> None:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


@pytest.fixture
def projects(tmp_path) -> Path:
    """Two projects sharing one image, with name variants and a blank point.

    The shared image is image 1: greenLED differs by 4 px between the projects and
    tailBase by 30 px.
    """
    root = tmp_path / "projects"
    for name in ("one", "two"):
        (root / name).mkdir(parents=True)
        (root / name / "config.yaml").write_text("Task: t\n")
    one = root / "one" / "labeled-data" / VIDEO
    two = root / "two" / "labeled-data" / VIDEO
    write_image(one / "img1.png", 1)
    write_image(one / "img2.png", 2)
    write_image(two / "img1.png", 1)
    nan = [np.nan, np.nan]
    write_csv(
        one / "CollectedData_a.csv",
        ["greenLED", "redLED_C", "tailBase"],
        ["img1.png", "img2.png"],
        [[[50, 50], [60, 50], [90, 90]], [[40, 40], nan, [80, 80]]],
        split_index=True,
    )
    write_csv(
        two / "CollectedData_b.csv",
        ["greenLED", "tailBase"],
        ["img1.png"],
        [[[54, 50], [90, 120]]],
        split_index=False,
    )
    return root
