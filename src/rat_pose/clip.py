"""Draw tracks on short pieces of a video, for a person to judge."""

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SIDE = 720  # height of the film, and width of each of its two views
# The points that people judge and correct: those labelled often, without the retired
# ones, which saved tracks leave out. Colours are blue, green, red.
COLORS = {
    "greenLED": (0, 255, 0),
    "redLED_C": (0, 0, 255),
    "nose": (255, 255, 255),
    "earL": (255, 200, 0),
    "earR": (0, 200, 255),
    "spine1": (255, 120, 255),
    "spine2": (255, 120, 255),
    "hindJointL": (255, 200, 0),
    "hindJointR": (0, 200, 255),
    "tailBase": (255, 255, 0),
    "tailMid": (180, 180, 0),
    "tailTip": (120, 120, 0),
}
CORE = ["greenLED", "redLED_C", "tailBase", "hindJointL", "hindJointR"]


def count_doubts(doubts: pd.DataFrame, n_frames: int) -> np.ndarray:
    """How many ``CORE`` points are missing, filled or jumping in each frame.

    LEDs that are too far apart count as one more.
    """
    change = np.zeros(n_frames + 1)
    for row in doubts[doubts.keypoint.isin([*CORE, "LEDs"])].itertuples():
        change[row.first_frame] += 1
        change[row.last_frame + 1] -= 1
    return np.cumsum(change[:-1])


def choose_moments(doubts: pd.DataFrame, n_frames: int, length: int) -> dict[str, int]:
    """First frames of three pieces: the most doubtful two, and an ordinary one.

    The pieces do not overlap. Doubt is as in ``count_doubts``.
    """
    if n_frames <= length:
        return {"whole video": 0}
    total = np.r_[0, np.cumsum(count_doubts(doubts, n_frames))]
    per_piece = total[length:] - total[:-length]  # by first frame
    worst = int(per_piece.argmax())
    moments = {"most doubtful": worst}
    free = np.abs(np.arange(len(per_piece)) - worst) >= length
    if free.any():
        second = int(np.where(free, per_piece, -1).argmax())
        moments["second most doubtful"] = second
        free &= np.abs(np.arange(len(per_piece)) - second) >= length
    if free.any():
        usual = np.abs(per_piece - np.median(per_piece))
        moments["ordinary"] = int(np.where(free, usual, np.inf).argmin())
    return moments


def write_clip(
    out: Path,
    video: Path,
    tracks: pd.DataFrame,
    moments: dict[str, int],
    *,
    length: int,
    fps: float,
    body: float,
) -> None:
    """Write an MP4 with the whole view on the left and a close-up on the right.

    Parameters
    ----------
    tracks : pd.DataFrame
        Columns image_id, keypoint, x, y; NaN is not drawn.
    moments : dict
        Title and first frame of each piece of ``length`` frames.
    body : float
        Body length in pixels, which sets the zoom.
    """
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    command += ["-s", f"{2 * SIDE}x{SIDE}", "-r", str(fps), "-i", "-", "-c:v"]
    command += ["libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(out)]
    film, position = cv2.VideoCapture(str(video)), 0
    shown = tracks[tracks.keypoint.isin(COLORS)].dropna(subset=["x", "y"])
    half = round(1.5 * body)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        assert writer.stdin is not None  # as it is a PIPE
        # in order and without jumping, which is not exact in every video
        for title, first in sorted(moments.items(), key=lambda item: item[1]):
            piece = shown[shown.image_id.between(first, first + length - 1)]
            center = piece.groupby("image_id")[["x", "y"]].median()
            center = center.reindex(range(first, first + length)).ffill().bfill()
            center = center.rolling(15, center=True, min_periods=1).mean()
            points = dict(list(piece.groupby("image_id")))
            while position < first and film.grab():
                position += 1
            for frame in range(first, first + length):
                read, image = film.read()
                if not read:
                    break
                position += 1
                view = _draw(
                    image, points.get(frame), center.loc[frame].to_numpy(), half
                )
                text = f"{title}, frame {frame}"
                cv2.rectangle(view, (0, SIDE - 34), (2 * SIDE, SIDE), (0, 0, 0), -1)
                cv2.putText(view, text, (10, SIDE - 11), 0, 0.6, (255, 255, 255), 1)
                writer.stdin.write(view.tobytes())
        writer.stdin.close()
    if writer.returncode:
        raise RuntimeError(f"ffmpeg could not write {out}")


def _draw(
    image: np.ndarray, points: pd.DataFrame | None, center: np.ndarray, half: int
) -> np.ndarray:
    """One frame of the film, shape (SIDE, 2 * SIDE, 3)."""
    image = cv2.convertScaleAbs(image, alpha=1.5, beta=15)  # recordings are dark
    height, width = image.shape[:2]
    scale, zoom = SIDE / max(height, width), SIDE / (2 * half)
    if not np.isfinite(center).all():
        center = np.array([width, height]) / 2
    corner = center - half
    whole = np.zeros((SIDE, SIDE, 3), np.uint8)
    small = cv2.resize(image, (int(width * scale), int(height * scale)))
    whole[: small.shape[0], : small.shape[1]] = small
    move = np.array([[zoom, 0, -corner[0] * zoom], [0, zoom, -corner[1] * zoom]])
    near = cv2.warpAffine(image, move, (SIDE, SIDE))
    for p in [] if points is None else points.itertuples():
        color = COLORS[p.keypoint]
        cv2.circle(whole, (int(p.x * scale), int(p.y * scale)), 3, color, -1)
        u, v = (int((a - b) * zoom) for a, b in zip((p.x, p.y), corner, strict=True))
        if 0 <= u < SIDE and 0 <= v < SIDE:
            cv2.circle(near, (u, v), 6, color, 2)
            cv2.putText(near, p.keypoint, (u + 9, v + 4), 0, 0.45, color, 1)
    return np.hstack([whole, near])
