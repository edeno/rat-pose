"""Find moments when a cable or the rail it hangs from crosses the rat.

    uv run records/scripts/hard_500/pick_wires.py

The cable hangs from a carriage on a rail over the track, which follows the rat. So it
shows as a long straight piece that is not in the still background and passes over the
body. A tail is also long and thin, but shorter, and starts at the body.

Writes ``runs/mining/wires.csv``, one row per frame, the longest line first per video.
Track edges are found too, so the frames to label (``wires.csv`` next to this script)
were chosen by eye from these.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

EVERY = 10  # look at every tenth frame
REACH = 2.0  # half the side of the part searched, in body lengths
NEAR = 0.45  # how close to the middle of the body a line must pass, in body lengths
BEYOND = 0.6  # how far past the middle it must go on both sides, in body lengths


def crossing_length(difference: np.ndarray, body: float) -> float:
    """Longest straight piece over the middle of a square picture, in body lengths."""
    edges = cv2.Canny(cv2.GaussianBlur(difference, (3, 3), 0), 20, 50)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, 40, minLineLength=int(body), maxLineGap=int(body * 0.3)
    )
    if lines is None:
        return 0.0
    a, b = np.split(lines.reshape(-1, 4) - difference.shape[0] / 2, 2, axis=1)
    length = np.linalg.norm(b - a, axis=1)
    along = (b - a) / length[:, None]
    distance = np.abs(a[:, 0] * along[:, 1] - a[:, 1] * along[:, 0])
    before, after = -(a * along).sum(1), (b * along).sum(1)
    over = (distance < NEAR * body) & (np.minimum(before, after) > BEYOND * body)
    return float(length[over].max() / body) if over.any() else 0.0


def search(video: str, body: float) -> pd.DataFrame:
    """Score the frames of one video in which the rat was found."""
    cv2.setNumThreads(1)
    track = pd.read_parquet(f"runs/mining/{video}.parquet")
    track = track[track.confidence > 0.6].groupby("image_id")
    middle = track[["x", "y"]].median()[track.size() >= 4]
    film = cv2.VideoCapture(f"runs/mining/{video}.mp4")
    frames, number = {}, 0
    while film.grab():
        if number % EVERY == 0:
            frames[number] = cv2.cvtColor(film.retrieve()[1], cv2.COLOR_BGR2GRAY)
        number += 1
    still = np.median(np.stack(list(frames.values())[::20]), 0).astype(np.uint8)
    half = int(REACH * body)
    rows = []
    for number, frame in frames.items():
        if number not in middle.index:
            continue
        x, y = middle.loc[number].astype(int)
        difference = cv2.absdiff(frame, still)
        # dark videos have faint cables, so stretch the contrast
        difference = cv2.convertScaleAbs(difference, alpha=90 / max(still.mean(), 30))
        difference = cv2.copyMakeBorder(
            difference, half, half, half, half, cv2.BORDER_CONSTANT
        )
        part = difference[y : y + 2 * half, x : x + 2 * half]
        rows.append((number, crossing_length(part, body)))
    found = pd.DataFrame(rows, columns=["frame", "length"])
    found = found[found.length > 0].sort_values("length", ascending=False)
    return found.assign(why="wire", video=video, body=body)


if __name__ == "__main__":
    body = pd.read_csv("runs/mining/moments.csv", usecols=["video", "body"])
    body = body.groupby("video").body.first()
    videos = [f.stem for f in sorted(Path("runs/mining").glob("*.parquet"))]
    videos = [v for v in videos if v in body.index]
    with ProcessPoolExecutor(12) as pool:
        found = list(pool.map(search, videos, body[videos]))
    pd.concat(found).to_csv("runs/mining/wires.csv", index=False)
    for video, rows in zip(videos, found, strict=True):
        print(video, len(rows), rows.length.head(3).round(1).tolist())
