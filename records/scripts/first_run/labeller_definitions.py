"""Do people put the rear and back points in the same place?

1. The same frame labelled more than once: how far apart.
2. Different people: where each puts a point along the line from the LEDs (0) to the
   tail base (1), in frames where the rat is stretched out.
"""

import numpy as np
import pandas as pd

from rat_pose.keypoints import canonical_name

BACK = ["hoodBase", "spine1", "spine2", "hindJointL", "hindJointR", "earL", "earR"]
TAIL = ["tailBase", "tailMid", "tailTip"]
points = pd.read_parquet("data/points.parquet")
images = pd.read_parquet("data/images.parquet").set_index("image_id")
placed = points[
    (points.state == "placed")
    & points.image_id.map(images.split).isin(["train", "val"])
]
x, y = (placed.pivot(index="image_id", columns="keypoint", values=v) for v in "xy")
hx, hy = (t[["greenLED", "redLED"]].mean(axis=1, skipna=False) for t in (x, y))
length = np.hypot(x.tailBase - hx, y.tailBase - hy)

s = pd.read_parquet("data/sources.parquet")
names = s[["source_keypoint", "source_project"]].drop_duplicates()
names["keypoint"] = [canonical_name(k, p) for k, p in names.to_numpy()]
s = s.merge(names, on=["source_keypoint", "source_project"])
s = s[
    s.image_id.isin(length.dropna().index)
    & s.keypoint.isin(BACK + TAIL + ["redLED", "greenLED"])
]
s = s.drop_duplicates(["image_id", "keypoint", "x", "y"])
g = s.groupby(["image_id", "keypoint"])
pair = g.agg(
    n=("x", "size"), dx=("x", np.ptp), dy=("y", np.ptp), who=("labeler", "nunique")
)
pair = pair[pair.n > 1].reset_index()
pair["apart"] = np.hypot(pair.dx, pair.dy) / pair.image_id.map(length)
print("same frame, different positions; body length from LEDs to tail base")
print(
    pair.groupby("keypoint")
    .agg(
        points=("apart", "size"),
        two_people=("who", lambda w: (w > 1).sum()),
        median=("apart", "median"),
        within_10=("apart", lambda a: (a <= 0.10).mean() * 100),
    )
    .round(3)
    .to_string()
)

animal = images.animal.reindex(length.index)
usual = length.groupby(animal).transform(lambda v: v.quantile(0.75))
straight = length > 0.85 * usual
ux, uy = (x.tailBase - hx) / length, (y.tailBase - hy) / length
who = (
    placed[placed.keypoint == "tailBase"]
    .set_index("image_id")
    .labeler.reindex(length.index)
)
rows = []
for k in BACK:
    along = ((x[k] - hx) * ux + (y[k] - hy) * uy) / length
    side = ((x[k] - hx) * uy - (y[k] - hy) * ux).abs() / length
    t = pd.DataFrame({"who": who, "animal": animal, "along": along, "side": side})[
        straight
    ].dropna(subset="along")
    for w, p in t.groupby("who"):
        if len(p) >= 40:
            rows.append(
                (
                    k,
                    w,
                    len(p),
                    p.animal.nunique(),
                    p.along.median(),
                    p.along.quantile(0.75) - p.along.quantile(0.25),
                    p.side.median(),
                )
            )
r = pd.DataFrame(
    rows, columns=["keypoint", "who", "frames", "rats", "along", "spread", "side"]
)
print("\nwhere each person puts it, rat stretched out")
print(r.round(2).to_string(index=False))
print(
    "\nrange between people",
    r.groupby("keypoint").along.agg(["min", "max", "size"]).round(2).to_string(),
)
