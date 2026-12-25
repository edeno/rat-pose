"""Pictures for judging by eye whether a recording's tracked points are right.

usage: view_tracks.py TRACKS.parquet RECORDING OUT [--frames 24] [--seed 0]
           [--at FRAME...] [--clip START SECONDS] [--gain 1]   (from the repository)

Writes OUT/sheet-N.jpg, two frames a sheet, drawn at random from the whole recording
(or the frames given with --at, as OUT/at-N.jpg).
A row holds the whole frame with the crop outlined, the crop as it is, and the crop with
the points of confidence 0.5 or more: the unmarked crop shows what a point covers.
With --clip, writes OUT/clip-START.mp4 instead: SECONDS of the recording from second
START with the points drawn on. --gain brightens dark recordings.
"""

import argparse
import itertools
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COLOURS = {  # blue, green, red
    "greenLED": (0, 255, 0),
    "redLED_C": (0, 0, 255),
    "nose": (255, 255, 255),
    "earL": (255, 200, 0),
    "earR": (255, 200, 0),
    "spine1": (0, 220, 220),
    "spine2": (0, 220, 220),
    "hindJointL": (255, 0, 255),
    "hindJointR": (255, 0, 255),
    "tailBase": (0, 140, 255),
    "tailMid": (0, 140, 255),
    "tailTip": (0, 140, 255),
}
CHAIN = ["spine1", "spine2", "tailBase", "tailMid", "tailTip"]
SIDE, ZOOM = 620, 40  # crop on the sheet and the least margin round the points, pixels


def points(rows: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """The confident drawn points of one frame, by name."""
    rows = rows[(rows.confidence >= 0.5) & rows.keypoint.isin(COLOURS)]
    return {r.keypoint: (r.x, r.y) for r in rows.itertuples()}


def draw(image: np.ndarray, found: dict, scale: float, corner=(0, 0)) -> np.ndarray:
    """The image with the points as small rings and the back and tail as a line."""
    image = image.copy()
    at = {
        k: tuple(int(round((v - c) * scale)) for v, c in zip(p, corner, strict=True))
        for k, p in found.items()
    }
    line = [at[k] for k in CHAIN if k in at]
    for a, b in itertools.pairwise(line):
        cv2.line(image, a, b, (0, 140, 255), 1, cv2.LINE_AA)
    for k, p in at.items():
        cv2.circle(image, p, 5, COLOURS[k], 2, cv2.LINE_AA)
    return image


def row(frame: np.ndarray, rows: pd.DataFrame, name: str) -> np.ndarray:
    """Whole frame, bare crop and marked crop side by side."""
    found = points(rows)
    height, width = frame.shape[:2]
    xy = np.array(list(found.values()) or [(width / 2, height / 2)])
    middle = (xy.min(0) + xy.max(0)) / 2
    half = max(np.ptp(xy, axis=0).max() / 2 + ZOOM, 60)
    corner = np.round(middle - half).astype(int)
    side = int(2 * half)
    pad = cv2.copyMakeBorder(frame, side, side, side, side, cv2.BORDER_CONSTANT)
    x, y = corner + side
    crop = cv2.resize(pad[y : y + side, x : x + side], (SIDE, SIDE), interpolation=2)
    whole = frame.copy()
    far = tuple(int(v) for v in corner + side)
    cv2.rectangle(whole, tuple(int(v) for v in corner), far, (0, 255, 255), 2)
    whole = cv2.resize(whole, (round(width * SIDE / height), SIDE))
    cv2.putText(whole, name, (8, 24), 0, 0.7, (0, 255, 255), 2)
    return np.hstack([whole, crop, draw(crop, found, SIDE / side, corner)])


parser = argparse.ArgumentParser()
parser.add_argument("tracks", type=Path)
parser.add_argument("recording", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--frames", type=int, default=24)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--at", type=int, nargs="+")
parser.add_argument("--clip", type=float, nargs=2)
parser.add_argument("--gain", type=float, default=1)
args = parser.parse_args()
tracks = pd.read_parquet(args.tracks)
last = tracks.image_id.max()
args.out.mkdir(parents=True, exist_ok=True)
video = cv2.VideoCapture(str(args.recording))
fps = video.get(cv2.CAP_PROP_FPS)
if args.clip:
    first = round(args.clip[0] * fps)
    wanted = list(range(first, min(last + 1, first + round(args.clip[1] * fps))))
else:
    draws = np.random.default_rng(args.seed).choice(last + 1, args.frames, False)
    wanted = sorted(args.at or (int(i) for i in draws))
by_frame = dict(list(tracks[tracks.image_id.isin(wanted)].groupby("image_id")))
writer, done = None, []
for i in range(wanted[-1] + 1):  # read in order: seeking can land on another frame
    assert video.grab(), i
    if i not in by_frame:
        continue
    frame = cv2.convertScaleAbs(video.retrieve()[1], alpha=args.gain)
    if not args.clip:
        done.append(row(frame, by_frame[i], str(i)))
        continue
    big = cv2.resize(frame, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    big = draw(big, points(by_frame[i]), 2)
    if writer is None:
        size = f"{big.shape[1]}x{big.shape[0]}"
        command = f"ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s {size}"
        command += f" -r {fps} -i - -vf scale=trunc(iw/2)*2:trunc(ih/2)*2"
        command += " -c:v libx264 -crf 23 -pix_fmt yuv420p"
        file = args.out / f"clip-{args.clip[0]:g}.mp4"
        writer = subprocess.Popen([*command.split(), str(file)], stdin=subprocess.PIPE)
    writer.stdin.write(big.tobytes())
if writer:
    writer.stdin.close()
    assert writer.wait() == 0
name = "at" if args.at else "sheet"
for n in range(0, len(done), 2):
    cv2.imwrite(str(args.out / f"{name}-{n // 2:02d}.jpg"), np.vstack(done[n : n + 2]))
