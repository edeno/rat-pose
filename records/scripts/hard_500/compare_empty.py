"""Find labels of ours that sit on something fixed, by comparing with the empty scene.

usage: compare_empty.py OUT.png [NAME-checked.json NAME-key.json]

The empty scene is the median of 60 frames spread over the tracked five minutes. Each
tail and hip point of added_labels.csv (and of a checked batch not saved yet) is listed
when the picture around it looks the same without the rat. OUT shows those frames, as
they are and empty. Look at each: a rat that hardly moved is in the "empty" scene too.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.drafting import Crop

POINTS = ["tailBase", "tailMid", "tailTip", "hindJointL", "hindJointR"]
ALIKE, HALF, CLOSE = 0.6, 10, 130  # correlation; pixels of the whole frame

out, *batch = sys.argv[1:]
labels = pd.read_csv("src/rat_pose/added_labels.csv")
labels = labels.assign(batch="saved")
if batch:
    checked, key = (json.loads(Path(f).read_text()) for f in batch)
    rows = []
    for frame, points in checked["frames"].items():
        k = key[frame]
        crop = Crop(k["x"], k["y"], k["side"], k["size"])
        for point, p in points.items():
            if p["state"] == "placed":
                x, y = crop.to_image(np.array([[p["x"], p["y"]]]))[0]
                rows.append((k["image_id"], k["recording"], k["frame"], point, x, y))
    new = pd.DataFrame(
        rows, columns=["image_id", "recording", "frame", "keypoint", "x", "y"]
    )
    labels = pd.concat([labels, new.assign(state="placed", batch="new")])
names = {}
for file in Path("records/hard-500").glob("*/key.json"):
    for frame, k in json.loads(file.read_text()).items():
        names[k["image_id"]] = (
            f"{file.parent.name.rsplit('-', 1)[0]} {frame}",
            k["video"],
        )
labels = labels[labels.keypoint.isin(POINTS) & (labels.state == "placed")]
found, strips = [], []
for video, g in labels.assign(video=labels.image_id.map(lambda i: names[i][1])).groupby(
    "video"
):
    clip = cv2.VideoCapture(f"runs/mining/{video}.mp4")
    total, frames = int(clip.get(cv2.CAP_PROP_FRAME_COUNT)), []
    for i in np.linspace(0, total - 50, 60).astype(int):
        clip.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, picture = clip.read()
        if ok:
            frames.append(picture)
    empty = np.median(frames, axis=0).astype("uint8")
    for image_id, points in g.groupby("image_id"):
        now = cv2.imread(f"data/added/{image_id}.png")
        pad = [
            cv2.copyMakeBorder(p, *[CLOSE] * 4, cv2.BORDER_REPLICATE)
            for p in (now, empty)
        ]
        same = {}
        for p in points.itertuples():
            x, y = round(p.x) + CLOSE, round(p.y) + CLOSE
            a, b = (
                q[y - HALF : y + HALF + 1, x - HALF : x + HALF + 1]
                .astype(float)
                .mean(axis=2)
                .ravel()
                for q in pad
            )
            if a.std() > 1 and b.std() > 1:
                same[p.keypoint] = np.corrcoef(a, b)[0, 1]
        alike = {k: round(v, 2) for k, v in same.items() if v >= ALIKE}
        if not alike:
            continue
        found.append((names[image_id][0], len(strips), alike))
        x, y = points.x.mean(), points.y.mean()
        x, y = (
            int(np.clip(x, 0, now.shape[1])) + CLOSE,
            int(np.clip(y, 0, now.shape[0])) + CLOSE,
        )
        pair = []
        for q in pad:
            part = q[
                max(y - CLOSE, 0) : y + CLOSE, max(x - CLOSE, 0) : x + CLOSE
            ].astype(float)
            part = cv2.resize(
                np.clip(part * min(6, 110 / (part.mean() + 1)), 0, 255).astype("uint8"),
                (480, 480),
            )
            pair.append(part)
        for p in points.itertuples():
            at = [
                int((v + CLOSE - c + CLOSE) * 480 / (2 * CLOSE))
                for v, c in ((p.x, x), (p.y, y))
            ]
            cv2.circle(
                pair[0], at, 6, (0, 0, 255) if p.keypoint in alike else (0, 255, 0), 1
            )
            cv2.circle(
                pair[1], at, 6, (0, 0, 255) if p.keypoint in alike else (0, 255, 0), 1
            )
        cv2.putText(
            pair[0], names[image_id][0][:34], (8, 24), 0, 0.7, (255, 255, 255), 2
        )
        strips.append(np.hstack(pair))
for row in found:
    print(*row)
strips += [np.zeros((480, 960, 3), "uint8")] * (-len(strips) % 4)
for n in range(0, len(strips), 20):
    part = strips[n : n + 20]
    cv2.imwrite(
        str(Path(out).with_stem(f"{Path(out).stem}-{n // 20}")),
        np.vstack([np.hstack(part[i : i + 4]) for i in range(0, len(part), 4)]),
    )
print(labels.image_id.nunique(), "frames compared,", len(found), "to look at")
