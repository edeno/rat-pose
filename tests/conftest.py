"""Small made-up projects, videos, tracks and models that several tests use."""

import json
import shutil
import subprocess
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from rat_pose import predict, teaching
from rat_pose.keypoints import KEYPOINTS
from rat_pose.model import Model, save_model
from rat_pose.tracks import DOUBT_COLUMNS, to_dlc
from rat_pose.train import build_config

VIDEO = "20230101_ratA_02_r1"
ONE_CSV = f"one/labeled-data/{VIDEO}/CollectedData_a.csv"
FPS = 30

# These import or use DeepLabCut without asking for it with the fixture ``dlc``.
NEED_DLC = [
    "test_adaptation.py",
    "test_cli.py",
    "test_scene.py",
    "test_scripts.py",
    "test_teaching.py",
    "test_track_video.py",
]
collect_ignore = [] if find_spec("deeplabcut") else NEED_DLC
if not find_spec("sleap_io"):
    collect_ignore += ["test_sleap_labels.py", "test_sleap_predict.py"]


@pytest.fixture
def dlc():
    """Skip a test where DeepLabCut is not installed."""
    return pytest.importorskip("deeplabcut")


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


def write_film(path: Path, frames: np.ndarray) -> Path:
    """Save frames, shape (n, height, width, 3) in BGR, as a video without loss."""
    height, width = frames.shape[1:3]
    command = f"ffmpeg -v error -f rawvideo -pix_fmt bgr24 -s {width}x{height} -r 30"
    command += f" -i - -c:v libx264 -qp 0 -pix_fmt yuv444p {path}"
    subprocess.run(command.split(), input=frames.tobytes(), check=True)
    return path


def save_raw(video: Path, path: Path) -> None:
    """Save the pictures of a video as a raw ``.h264`` recording.

    The conversion is named because ffmpeg guesses from the first bytes whether it is
    needed, and is wrong for some lengths of the first picture.
    """
    command = f"ffmpeg -v error -i {video} -c copy -bsf:v h264_mp4toannexb {path}"
    subprocess.run(command.split(), check=True)


def write_image(path: Path, seed: int, size=(200, 160)) -> None:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


@pytest.fixture
def projects(tmp_path) -> Path:
    """Two projects sharing one image, with name variants and a blank point.

    The shared image is image 1: greenLED differs by 4 and 2 px between the projects and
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
        [[[54, 52], [90, 120]]],
        split_index=False,
    )
    return root


def doubts_of(*rows):
    return pd.DataFrame(rows, columns=DOUBT_COLUMNS)


def save_tracks(table, path):
    """Write tracks as ``rat-pose track`` does."""
    h5 = dict(key="df_with_missing", format="table", mode="w")
    to_dlc(table, "RatPose_m-1").to_hdf(path, **h5)


@pytest.fixture(scope="session")
def film(tmp_path_factory):
    """240 frames whose brightness gives their number."""
    level = np.arange(240, dtype=np.uint8)[:, None, None, None]
    path = tmp_path_factory.mktemp("film") / "film.mp4"
    return write_film(path, np.broadcast_to(level, (240, 240, 320, 3)))


@pytest.fixture
def tracked(tmp_path, film):
    """A video whose brightness gives the frame number, and its saved tracks."""
    video = tmp_path / "20300101_ratX_02_r1.mp4"
    n, size = 240, (320, 240)
    shutil.copyfile(film, video)
    table = pd.concat(
        pd.DataFrame(
            {
                "image_id": range(n),
                "keypoint": k,
                "x": 100.0 + i,
                "y": 120.0,
                "confidence": 0.9,
            }
        )
        for i, k in enumerate(KEYPOINTS)
    )
    table.loc[(table.keypoint == "nose"), ["x", "y"]] = np.nan
    stem = tmp_path / "out"
    save_tracks(table, f"{stem}_filtered.h5")
    doubts_of().to_csv(f"{stem}_doubts.csv", index=False)
    summary = tmp_path / "out_summary.json"
    details = {"video": str(video), "frames": n, "fps": FPS, "version": "m-1"}
    summary.write_text(json.dumps(details))
    return video, size, table, summary


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A model whose rat stands still, so that only the handling of files is real."""

    def track_video(video, *_):
        n = predict.count_frames(video)
        place = {k: (100.0 + i, 120.0) for i, k in enumerate(KEYPOINTS)}
        return pd.DataFrame(
            [(i, k, *xy, 0.9) for k, xy in place.items() for i in range(n)],
            columns=["image_id", "keypoint", "x", "y", "confidence"],
        )

    monkeypatch.setattr(predict, "track_video", track_video)
    return Model(tmp_path, {"name": "m", "md5": {"pose.pt": "1", "finder.pt": "2"}})


def save_shared(tmp_path, *, scene=False):
    """A saved model whose weights are text, to see which part was continued."""
    build_config(tmp_path / "run", 1, 0, None, scene=scene)
    for part in ("pose", "finder"):
        (tmp_path / f"{part}.pt").write_text(f"shared {part}")
    return save_model(
        tmp_path / "m-1",
        "m-1",
        tmp_path / "run/train/pytorch_config.yaml",
        tmp_path / "pose.pt",
        tmp_path / "finder.pt",
    )


@pytest.fixture
def shared(tmp_path):
    return save_shared(tmp_path)


@pytest.fixture
def taught(monkeypatch):
    """What each part was given to learn, by trainings that only take notes."""
    seen = {}

    def continue_part(part):
        def run(folder, coco, config, start, rate, seed=0, device=None):
            assert Path(start).read_text() == f"shared {part}"
            seen[part] = {
                i["file_name"]: cv2.imread(i["file_name"]).mean()
                for i in coco["images"]
            }
            seen[f"{part} boxes"] = [a["bbox"] for a in coco["annotations"]]
            seen[f"{part} channels"] = {
                cv2.imread(i["file_name"], cv2.IMREAD_UNCHANGED).shape[2]
                for i in coco["images"]
            }
            seen[f"{part} shown"] = shown = [
                np.reshape(a["keypoints"], (-1, 3)) for a in coco["annotations"]
            ]
            placed = np.any([flat[:, 2] == 2 for flat in shown], axis=0)
            seen[f"{part} points"] = {KEYPOINTS[i] for i in np.flatnonzero(placed)}
            folder.mkdir()
            (folder / "new.pt").write_text(f"adapted {part}")
            return folder / "new.pt"

        return run

    monkeypatch.setattr(teaching, "adapt_pose", continue_part("pose"))
    monkeypatch.setattr(teaching, "adapt_finder", continue_part("finder"))
    return seen
