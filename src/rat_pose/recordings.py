"""Recordings, and the files that tracking writes for each."""

import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np


@contextmanager
def rewindable(video: Path, fps: float | None, folder: Path) -> Iterator[Path]:
    """The video itself, or a copy in ``folder`` while a raw ``.h264`` one is in use.

    A raw recording has no index, so single frames cannot be looked up in it.
    """
    if video.suffix != ".h264":
        yield video
        return
    with tempfile.TemporaryDirectory(dir=folder) as work:
        copy = Path(work) / f"{video.stem}.mp4"
        command = ["ffmpeg", "-y", "-v", "error", "-framerate", str(fps or 30)]
        command += ["-i", str(video), "-c", "copy", str(copy)]
        made = subprocess.run(command, capture_output=True, text=True)
        if made.returncode:
            raise ValueError(f"{video} cannot be read: {made.stderr.strip()}")
        yield copy


def is_damaged(video: Path) -> bool:
    """Whether a recording has pictures that ffmpeg cannot decode without a complaint.

    A raw recording does not say how many frames it should have, so lost frames cannot
    be counted. A clean cut goes unnoticed, and so can a loss of whole frames.
    """
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video)]
    command += ["-f", "null", "-"]
    return bool(subprocess.run(command, capture_output=True).stderr)


def save_images(video: Path, frames: list[int], folder: Path) -> list[str]:
    """Save these frames as PNG by reading from the start, which is always exact."""
    film, names, wanted = cv2.VideoCapture(str(video)), [], set(frames)
    for number in range(max(frames, default=-1) + 1):
        if not film.grab():
            raise ValueError(f"{video} ends before frame {number}")
        if number in wanted:
            names.append(f"img{number:07}.png")
            cv2.imwrite(str(folder / names[-1]), film.retrieve()[1])
    return names


def load_picture(path: str | Path) -> np.ndarray:
    """A picture as OpenCV reads it: shape (height, width, 3), 8 bit, BGR.

    Raises
    ------
    ValueError
        If it is missing or broken, for which OpenCV gives no error.
    """
    picture = cv2.imread(str(path))
    if picture is None:
        raise ValueError(f"{path} cannot be read: it is missing or not whole")
    return picture


def result_files(stem: str | Path) -> dict[str, Path]:
    """The files that ``track`` writes for one video, which start alike."""
    return {
        "raw": Path(f"{stem}.h5"),
        "filtered": Path(f"{stem}_filtered.h5"),
        "doubts": Path(f"{stem}_doubts.csv"),
        "summary": Path(f"{stem}_summary.json"),
        "clip": Path(f"{stem}_clip.mp4"),
    }


def files_beside(summary: Path) -> dict[str, Path]:
    """All ``result_files`` of the video with this ``_summary.json``."""
    return result_files(str(summary).removesuffix("_summary.json"))


def recording(details: dict) -> Path:
    """The video that a ``_summary.json`` of ``track`` is about, which must exist."""
    video = Path(details["video"])
    if not video.exists():
        raise ValueError(
            f"the recording {video} is gone: put it back, or track it anew"
        )
    return video


def require_one_each(results: list[dict], advice: str) -> None:
    """Refuse summaries of ``track`` that are not each about a video of its own.

    Raises
    ------
    ValueError
        If a recording is gone or given twice, or if two have the same file name, by
        which their frames are told apart. ``advice`` says what to do about the last.
    """
    given: dict[str, dict] = {}
    for details in results:
        name = recording(details).stem
        before = given.setdefault(name, details)
        if before["video"] != details["video"]:
            raise ValueError(
                f"{before['video']} and {details['video']} have the same file name: "
                f"{advice}"
            )
        if before is not details:
            raise ValueError(
                f"{name} is given twice, tracked with {before['version']} and with "
                f"{details['version']}: give one result for each video"
            )


def shares(n: int, videos: int) -> list[int]:
    """``n`` frames divided over the videos as evenly as possible."""
    return [n // videos + (i < n % videos) for i in range(videos)]
