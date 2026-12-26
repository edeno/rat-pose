"""Frames beside an unmarked copy, with the labeller's points and the model's.

usage: view_fill.py OUT KIND [RIG,RIG]   (from the repository, PYTHONPATH=src)

Reads labels.csv of body-fill and body-fill-base (collect_fill.py). KIND: ``tail``, a
tail point more than 0.1 body lengths from the model's sure one, or a tip called hidden
where the model is at 0.8 or more; ``hips`` and ``spine``, more than 0.15 away; ``bar``,
every frame with a tail point placed. Circles: the labeller; crosses: the model, with
the points in question named. Writes OUT-N.jpg, eight frames each.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.build import read_dataset

COLOURS = {  # blue, green, red
    "spine1": (0, 255, 255),
    "spine2": (0, 180, 255),
    "hindJointL": (255, 0, 255),
    "hindJointR": (255, 120, 255),
    "tailBase": (0, 100, 255),
    "tailMid": (0, 255, 120),
    "tailTip": (255, 255, 0),
}
SIDE, ROWS = 470, 4
out, kind = sys.argv[1], sys.argv[2]
images, _, _ = read_dataset(Path("data-next"))
paths = images.set_index("image_id").path
batches = ["body-fill", "body-fill-base"]
files = [Path("runs/rig_bodies") / b / "labels.csv" for b in batches]
labels = pd.concat(
    pd.read_csv(f).assign(batch=b) for f, b in zip(files, batches, strict=True)
)
if len(sys.argv) > 3:
    labels = labels[labels.environment.isin(sys.argv[3].split(","))]
placed, sure = labels.state == "placed", labels.c_model >= 0.5
tail = labels.keypoint.str.startswith("tail")
if kind == "tail":
    tip = labels.keypoint == "tailTip"
    ask = tail & placed & sure & (labels.apart > 0.1)
    ask |= tip & ~placed & (labels.c_model >= 0.8)
elif kind == "bar":
    ask = tail & placed
else:
    part = labels.keypoint.str.startswith("hind" if kind == "hips" else "spine")
    ask = part & placed & sure & (labels.apart > 0.15)
labels = labels.assign(ask=ask)
tiles = []
for image_id, rows in labels.groupby("image_id"):
    asked = rows[rows.ask]
    if asked.empty:
        continue
    picture = cv2.imread(paths[image_id])
    seen = rows[(rows.state == "placed") | (rows.c_model >= 0.5)]
    spots = np.vstack([rows[["x", "y"]], seen[["x_model", "y_model"]]])
    low, high = np.nanmin(spots, 0), np.nanmax(spots, 0)
    side = max(*(high - low), rows.body_length.iloc[0]) * 1.25
    corner = (low + high - side) / 2
    scale = SIDE / side
    move = np.float32([[scale, 0, -corner[0] * scale], [0, scale, -corner[1] * scale]])
    plain = cv2.warpAffine(picture, move, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    bright = plain / max(np.percentile(plain, 99.5), 1)
    plain = (np.clip(bright, 0, 1) ** 0.6 * 255).astype(np.uint8)
    drawn = plain.copy()
    for r in rows.itertuples():
        colour = COLOURS[r.keypoint]
        name = f"{r.keypoint} {r.c_model:.2f}" if r.ask else ""
        if r.state == "placed":
            at = ((np.array([r.x, r.y]) - corner) * scale).astype(int)
            cv2.circle(drawn, at, 6, colour, 2 if r.ask else 1)
            cv2.putText(drawn, name, at + [9, -5], 0, 0.42, colour, 1)
        if r.ask and r.c_model >= 0.5:
            at = ((np.array([r.x_model, r.y_model]) - corner) * scale).astype(int)
            cv2.drawMarker(drawn, at, colour, cv2.MARKER_TILTED_CROSS, 12, 2)
            if r.state != "placed":
                cv2.putText(drawn, name + " model", at + [9, 12], 0, 0.42, colour, 1)
    first = rows.iloc[0]
    title = f"{len(tiles)} {first.batch[9:] or 'fill'} {first.number:03d} "
    title += f"{first.animal} {first.environment}"
    cv2.putText(plain, title, (6, 14), 0, 0.45, (255, 255, 255), 1)
    tiles.append(np.hstack([plain, drawn]))
print(len(tiles), "frames", labels[labels.ask].groupby("keypoint").size().to_dict())
for n in range(0, len(tiles), 2 * ROWS):
    part = tiles[n : n + 2 * ROWS]
    part += [np.zeros_like(part[0])] * (2 * ROWS - len(part))
    sheet = np.vstack([np.hstack(part[i : i + 2]) for i in range(0, 2 * ROWS, 2)])
    cv2.imwrite(f"{out}-{n // (2 * ROWS)}.jpg", sheet)
