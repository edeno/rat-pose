"""Show another DeepLabCut model's tracking beside ours, on the same frames.

usage: compare_video.py VIDEO THEIRS.h5 OURS.h5 OUT_STEM   (from the repository)

Writes OUT_STEM_full.mp4, the whole recording, and OUT_STEM_differences.mp4: ten
ordinary seconds, then the eight stretches of six seconds in which the two part most.
Left theirs, right ours; above the surroundings of the rat, below the whole picture.
Both are drawn as they come from the model, without cleaning, where the model is sure:
at a likelihood of 0.6 (theirs, the pcutoff of their project) or 0.5 (ours). A stretch
counts by how far the two lights and the tail base are apart, in body lengths and at
most half of one, where a point that only one of them is sure of counts as half.
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SURE = {"theirs": 0.6, "ours": 0.5}
SHARED = {"greenLED": "greenLED", "redLED_C": "redLED", "tailBase": "tailBase"}
COLOURS = {  # BGR
    "greenLED": (80, 255, 80),
    "redLED_C": (80, 80, 255),
    "redLED": (80, 80, 255),
    "tailBase": (255, 255, 0),
    "head": (255, 255, 255),
    "back": (0, 200, 255),
    "nose": (255, 255, 255),
    "earL": (255, 160, 60),
    "earR": (0, 170, 255),
    "spine1": (240, 130, 240),
    "spine2": (240, 130, 240),
    "hindJointL": (255, 160, 60),
    "hindJointR": (0, 170, 255),
    "tailMid": (170, 170, 0),
    "tailTip": (120, 120, 0),
}
ZOOM, STRIP, TITLE = 640, 320, 60
STRETCH, ORDINARY, MOMENTS, APART = 6, 10, 8, 20  # seconds, seconds, count, seconds

video, theirs, ours, out = Path(sys.argv[1]), *sys.argv[2:5]
tables = {}
for who, file in (("theirs", theirs), ("ours", ours)):
    table = pd.read_hdf(file).droplevel(0, axis=1).reset_index(drop=True)
    names = [n for n in COLOURS if n in table.columns.get_level_values(0)]
    xy = np.stack([table[n][["x", "y"]].to_numpy() for n in names], axis=1)
    sure = np.stack([table[n].likelihood >= SURE[who] for n in names], axis=1)
    tables[who] = names, np.where(sure[..., None], xy, np.nan)
(their_names, their_xy), (our_names, our_xy) = tables["theirs"], tables["ours"]
film = cv2.VideoCapture(str(video))
n, fps = int(film.get(cv2.CAP_PROP_FRAME_COUNT)), film.get(cv2.CAP_PROP_FPS)
if not n == len(their_xy) == len(our_xy):
    raise ValueError(f"{n} frames, but {len(their_xy)} and {len(our_xy)} tracked")

a = np.stack([their_xy[:, their_names.index(t)] for t in SHARED.values()], axis=1)
b = np.stack([our_xy[:, our_names.index(o)] for o in SHARED], axis=1)
head = np.nanmean(b[:, :2], axis=1)
length = np.nanquantile(np.linalg.norm(head - b[:, 2], axis=1), 0.9)
apart = np.linalg.norm(a - b, axis=2) / length
one = np.isfinite(a[..., 0]) != np.isfinite(b[..., 0])
part = np.where(one, 0.5, np.minimum(np.nan_to_num(apart), 0.5)).max(axis=1)
middle = pd.DataFrame(np.nanmedian(np.concatenate([a, b], axis=1), axis=1))
middle = middle.interpolate(limit_direction="both")
middle = middle.rolling(round(fps), center=True, min_periods=1).mean().to_numpy()

span = round(STRETCH * fps)
score = pd.Series(part).rolling(span).mean().to_numpy()[span - 1 :]
starts: list[int] = []
for start in np.argsort(-score, kind="stable"):
    if all(abs(start - other) >= APART * fps for other in starts):
        starts.append(int(start))
    if len(starts) == MOMENTS:
        break
wide = round(ORDINARY * fps)
calm = pd.Series(part).rolling(wide).mean().to_numpy()[wide - 1 :]
moved = pd.Series(np.linalg.norm(np.diff(middle, axis=0, prepend=middle[:1]), axis=1))
moved = moved.rolling(wide).sum().to_numpy()[wide - 1 :]
ordinary = int(np.argmax(np.where(calm <= np.median(calm), moved, -1)))
pieces = [(ordinary, wide, "ordinary")]
pieces += [(s, span, f"difference {i + 1}") for i, s in enumerate(starts)]
print(f"body length {length:.0f} px; pieces {pieces}")


def text(image, words, at, colour=(255, 255, 255), size=0.6):
    cv2.putText(image, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, 16)


def panel(frame, i, names, xy, title):
    """One model's half: the rat's surroundings above, the whole picture below."""
    half = int(1.5 * length)
    x, y = np.round(middle[i]).astype(int)
    padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT)
    x, y = np.clip([x, y], 0, [frame.shape[1], frame.shape[0]])
    near = padded[y : y + 2 * half, x : x + 2 * half]
    near = cv2.resize(near, (ZOOM, ZOOM), interpolation=cv2.INTER_CUBIC)
    scale = STRIP / frame.shape[0]
    whole = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for name, point in zip(names, xy[i], strict=True):
        if np.isfinite(point[0]):
            at = np.round((point - [x, y] + half) * ZOOM / (2 * half)).astype(int)
            cv2.circle(near, at.tolist(), 7, COLOURS[name], 2, 16)
            at = np.round(point * scale).astype(int)
            cv2.circle(whole, at.tolist(), 2, COLOURS[name], -1, 16)
    canvas = np.zeros((TITLE + ZOOM + STRIP, ZOOM, 3), np.uint8)
    text(canvas, title, (10, 24), size=0.7)
    for k, name in enumerate(names):
        row, column = divmod(k, 7)
        text(canvas, name, (10 + 90 * column, 42 + 14 * row), COLOURS[name], 0.38)
    canvas[TITLE : TITLE + ZOOM] = near
    left = (ZOOM - whole.shape[1]) // 2
    canvas[TITLE + ZOOM :, left : left + whole.shape[1]] = whole
    return canvas


def draw(frame, i, note):
    halves = [
        panel(frame, i, their_names, their_xy, "their model"),
        panel(frame, i, our_names, our_xy, "shared model"),
    ]
    page = np.hstack(halves)
    cv2.line(page, (ZOOM, 0), (ZOOM, page.shape[0]), (90, 90, 90), 1)
    minutes, seconds = divmod(i / fps, 60)
    text(page, f"{note}  {int(minutes)}:{seconds:04.1f}  frame {i}", (ZOOM - 330, 24))
    return page


def writer(name):
    size = f"{2 * ZOOM}x{TITLE + ZOOM + STRIP}"
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    command += ["-s", size, "-r", str(fps), "-i", "-", "-c:v", "libx264"]
    command += ["-crf", "27", "-preset", "veryfast", "-threads", "8"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", name]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


kept: dict[int, list] = {j: [] for j in range(len(pieces))}
full = writer(f"{out}_full.mp4")
for i in range(n):
    there, frame = film.read()
    if not there:
        raise ValueError(f"{video} ends before frame {i}")
    full.stdin.write(draw(frame, i, "").tobytes())
    for j, (start, count, _) in enumerate(pieces):
        if start <= i < start + count:
            kept[j].append(cv2.imencode(".png", frame)[1])
full.stdin.close()
short = writer(f"{out}_differences.mp4")
for j, (start, _, note) in enumerate(pieces):
    for k, coded in enumerate(kept[j]):
        page = draw(cv2.imdecode(coded, cv2.IMREAD_COLOR), start + k, note)
        short.stdin.write(page.tobytes())
short.stdin.close()
if full.wait() or short.wait():
    raise RuntimeError("ffmpeg failed")
