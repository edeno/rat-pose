"""Pixel error of run `first`: validation rats (finder boxes) and training frames (boxes from labels)."""

import numpy as np
import pandas as pd

S = "runs/scratch/"
points = pd.read_parquet("data/points.parquet")
points = points[points.state == "placed"][["image_id", "keypoint", "x", "y"]]
images = pd.read_parquet("data/images.parquet")
val = images.image_id[images.split == "val"]


def distance(table, images):
    both = points[points.image_id.isin(images)].merge(
        table, on=["image_id", "keypoint"], suffixes=("", "_p")
    )
    return both.assign(px=np.hypot(both.x - both.x_p, both.y - both.y_p))


v = distance(
    pd.read_parquet("runs/shared/first/val/pose024_finder002/predictions.parquet"), val
)
print("points", len(v), "no prediction", v.px.isna().sum())
g = v.groupby("keypoint").px
sure = v[v.confidence >= 0.6].groupby("keypoint").px
out = pd.DataFrame(
    {
        "n": g.size(),
        "median": g.median(),
        "mean": g.mean(),
        "rmse": g.apply(lambda d: np.sqrt((d**2).mean())),
        "mean_sure": sure.mean(),
        "median_sure": sure.median(),
        "share_sure": sure.size() / g.size(),
    }
)
print(out[out.n >= 20].round(2).to_string())
for name, d in (
    ("all", v),
    ("sure", v[v.confidence >= 0.6]),
    ("all but tailTip", v[v.keypoint != "tailTip"]),
):
    print(
        name,
        "mean",
        round(d.px.mean(), 2),
        "rmse",
        round(np.sqrt((d.px**2).mean()), 2),
        "median",
        round(d.px.median(), 2),
    )
