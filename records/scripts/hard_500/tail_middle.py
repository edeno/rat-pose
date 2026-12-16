"""Is the middle of the tail lost, or only placed loosely along the tail?

Splits each error into the part along the tail (the labelled base to tip line) and the part
across it, and compares where each labeller put the middle.
"""

from pathlib import Path

import numpy as np
import pandas as pd

points = pd.read_parquet("data/points.parquet")
points = points[points.state == "placed"]
tail = points[points.keypoint.isin(["tailBase", "tailMid", "tailTip"])]
xy = tail.pivot(index="image_id", columns="keypoint", values=["x", "y"]).dropna()
base, mid, tip = (
    np.c_[xy["x"][k], xy["y"][k]] for k in ("tailBase", "tailMid", "tailTip")
)
upper, lower = np.linalg.norm(mid - base, axis=1), np.linalg.norm(tip - mid, axis=1)
images = pd.read_parquet("data/images.parquet").set_index("image_id")
where = pd.DataFrame({"share": upper / (upper + lower), "upper": upper}, index=xy.index)
where["labeler"] = (
    tail[tail.keypoint == "tailMid"].set_index("image_id").labeler.reindex(where.index)
)
where[["animal", "split"]] = images[["animal", "split"]].reindex(where.index)
use = where[where.split.isin(["train", "val"])]
print("share of the base-to-tip length at which the middle was put")
print(
    use.groupby("labeler")
    .share.describe(percentiles=[0.1, 0.5, 0.9])
    .round(2)
    .to_string()
)
print(
    use.groupby("animal")
    .share.describe(percentiles=[0.1, 0.5, 0.9])
    .round(2)
    .to_string()
)

axis = (tip - base) / np.linalg.norm(tip - base, axis=1, keepdims=True)
truth = pd.DataFrame({"mx": mid[:, 0], "my": mid[:, 1]}, index=xy.index)
truth[["ax", "ay"]] = axis
truth["length"] = upper + lower
truth["straight"] = np.linalg.norm(tip - base, axis=1) / (upper + lower)
for run, folder in (
    ("tight", "practice_vary/val/pose030_finder010_practice"),
    ("roomy", "practice_vary_room/val/pose030_finder008_practice_room"),
):
    found = pd.read_parquet(Path("runs/shared") / folder / "predictions.parquet")
    found = found[found.keypoint == "tailMid"].set_index("image_id")
    t = truth.join(found[["x", "y", "confidence", "box_w"]], how="inner").dropna()
    off = t[["x", "y"]].to_numpy() - t[["mx", "my"]].to_numpy()
    along = (off * t[["ax", "ay"]].to_numpy()).sum(axis=1) / t.length
    across = (off[:, 1] * t.ax - off[:, 0] * t.ay) / t.length
    both = pd.DataFrame({"along": along, "across": across})
    for name, part in (("all", both), ("straight tails", both[t.straight > 0.97])):
        size = part.abs()
        print(
            f"{run}, {name}: {len(part)} frames; parts of the tail's length:",
            f"along median {size.along.median():.3f} (signed {part.along.median():.3f},",
            f"towards the tip is positive), across {size.across.median():.3f};",
            f"within 0.1 across {(size.across < 0.1).mean():.2f}",
            f"and along {(size.along < 0.1).mean():.2f}",
        )
