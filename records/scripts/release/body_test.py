"""Body points of pose runs against the body labels Claude placed in the test rigs.

usage: body_test.py RIG RUN [RUN ...]   (from the repository, PYTHONPATH=src)

RUN is a pose run scored behind the finder of without_fork-track (rig_points.py), at
each saved epoch that has predictions for RIG. The labels are the hips two labellers
agreed on (runs/rig_bodies/*/pairs.csv, at the middle of the two) and the points one
labeller added (runs/rig_bodies/*/labels.csv). SIDE=held keeps only the rats held out
for scoring (rig_bodies/split.py), for a rig whose other rats' labels were trained.

Prints and writes to runs/rig_points/body_test_RIG.csv, by run, epoch and group of
points: the labels, how many the model has within a tenth of a body length (right), at
confidence 0.5 or more (sure) and both (usable), and the median distance.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "records/scripts/rig_bodies")
from split import HELD_OUT_RATS

GROUPS = {
    "hips": ["hindJointL", "hindJointR"],
    "spine": ["spine1", "spine2"],
    "tailMid": ["tailMid"],
    "tailTip": ["tailTip"],
}
NEAR, SURE, EPOCHS = 0.1, 0.5, (6, 12, 18, 24, 30)
rig, runs = sys.argv[1], sys.argv[2:]
root = Path("runs/rig_bodies")
keep = ["image_id", "keypoint", "animal", "body_length", "x", "y"]
pairs = pd.concat([pd.read_csv(file) for file in sorted(root.glob("*/pairs.csv"))])
agreed = pairs[
    (pairs.state_a == "placed")
    & (pairs.state_b == "placed")
    & (pairs.a_b <= NEAR)
    & pairs.keypoint.isin(GROUPS["hips"])
]
agreed = agreed.assign(x=(agreed.x_a + agreed.x_b) / 2, y=(agreed.y_a + agreed.y_b) / 2)
single = pd.concat([pd.read_csv(file) for file in sorted(root.glob("*/labels.csv"))])
single = single[single.state == "placed"]
labels = pd.concat([agreed[[*keep, "environment"]], single[[*keep, "environment"]]])
labels = labels[labels.environment == rig]
if os.environ.get("SIDE") == "held":
    labels = labels[labels.animal.isin(HELD_OUT_RATS[rig])]
if labels.duplicated(["image_id", "keypoint"]).any():
    raise ValueError("a point is labelled in two batches")
group = {name: g for g, names in GROUPS.items() for name in names}
labels = labels.assign(group=labels.keypoint.map(group)).dropna(subset="group")

rows = []
for run in runs:
    for epoch in EPOCHS:
        folder = run if epoch == 30 else f"{run}-{epoch}"
        file = Path("runs/rig_points", f"{folder}+without_fork-track", rig)
        if not (file / "predictions.parquet").exists():
            continue
        found = pd.read_parquet(file / "predictions.parquet")
        both = labels.merge(
            found, on=["image_id", "keypoint"], suffixes=("", "_model"), how="left"
        )
        off = np.hypot(both.x - both.x_model, both.y - both.y_model) / both.body_length
        both = both.assign(right=off <= NEAR, sure=both.confidence >= SURE, off=off)
        both["usable"] = both.right & both.sure
        for name, part in both.groupby("group"):
            rows.append(
                {
                    "run": run,
                    "epoch": epoch,
                    "points": name,
                    "labels": len(part),
                    "right": part.right.mean() * 100,
                    "sure": part.sure.mean() * 100,
                    "usable": part.usable.mean() * 100,
                    "median_off": part.off.median(),
                    "rats": part.animal.nunique(),
                    "least_rat_usable": part.groupby("animal").usable.mean().min()
                    * 100,
                }
            )
table = pd.DataFrame(rows)
side = "_held" if os.environ.get("SIDE") == "held" else ""
table.to_csv(f"runs/rig_points/body_test_{rig}{side}.csv", index=False)
pd.set_option("display.width", 250)
wide = table.pivot_table(index=["points", "epoch"], columns="run", values="usable")
print("usable, % of labels:")
print(wide[runs].round(1).to_string())
print(table[table.epoch == 30].round(2).to_string(index=False))
