"""Where people put each body label along the rat, by rig and rat.

usage: label_places.py   (from the repository, PYTHONPATH=src)

From the labels alone: each body point's place along the line from the middle of the
lights to the tail base (0 at the lights, 1 at the tail base) and across it, in body
lengths. Prints the median by rig and rat for head, back and the left hip; writes every
label's place to runs/label_places/places.parquet. Rats whose medians differ mark
different spots under one name.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.build import read_dataset

images, points, _ = read_dataset(Path("data-final"))
p = points[points.state == "placed"]
w = p.pivot_table(
    index="image_id", columns="keypoint", values=["x", "y"], aggfunc="first"
)


def xy(k):
    return np.stack([w["x"][k], w["y"][k]], 1)


led = np.nanmean(
    np.stack([xy("greenLED"), xy("redLED_C")]), 0
)  # either light if one is missing
tail = xy("tailBase")
axis = tail - led
length = np.linalg.norm(axis, axis=1)
unit = axis / length[:, None]
rows = []
for k in [
    "head",
    "nose",
    "earL",
    "earR",
    "hoodBase",
    "back",
    "spine1",
    "spine2",
    "forelimbL",
    "forelimbR",
    "hindJointL",
    "hindJointR",
]:
    d = xy(k) - led
    rows.append(
        pd.DataFrame(
            {
                "image_id": w.index,
                "point": k,
                "along": (d * unit).sum(1) / length,
                "across": (-d[:, 0] * unit[:, 1] + d[:, 1] * unit[:, 0]) / length,
            }
        )
    )
g = (
    pd.concat(rows)
    .dropna()
    .merge(
        images[["image_id", "environment", "animal", "split", "video"]], on="image_id"
    )
)
g.to_parquet("runs/label_places/places.parquet")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
for k in ["head", "back", "hindJointL"]:
    t = (
        g[g.point == k]
        .groupby(["environment", "animal"])
        .agg(
            n=("along", "size"),
            along=("along", "median"),
            iqr=("along", lambda s: s.quantile(0.75) - s.quantile(0.25)),
            across=("across", "median"),
        )
    )
    print("==", k)
    print(t[t.n >= 15].round(2).to_string())
