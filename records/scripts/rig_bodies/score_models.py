"""How close are a model's body points to the labels two blind labellers agree on?

usage: score_models.py RUN [RUN ...]   (from the repository, PYTHONPATH=src:records/scripts/rig_bodies)

RUN is a folder of runs/rig_points (a pose model behind a finder, from rig_points.py).
The labels are every point of every batch in runs/rig_bodies/*/pairs.csv that both
labellers placed within a tenth of a body length of each other, taken at the middle of
the two. A model's point is right when it is within a tenth of a body length of that.
Prints, for each run and point, how many are right of all and of those the model gives
a confidence of 0.5 or more, and writes runs/rig_bodies/models.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from split import POINTS

NEAR = 0.1  # of a body length
SURE = 0.5  # the model's confidence

root = Path("runs/rig_bodies")
pairs = pd.concat([pd.read_csv(file) for file in sorted(root.glob("*/pairs.csv"))])
assert not pairs.duplicated(["image_id", "keypoint"]).any()
agreed = pairs[
    (pairs.state_a == "placed") & (pairs.state_b == "placed") & (pairs.a_b <= NEAR)
]
agreed = agreed.assign(x=(agreed.x_a + agreed.x_b) / 2, y=(agreed.y_a + agreed.y_b) / 2)
labels = agreed[["image_id", "keypoint", "environment", "body_length", "x", "y"]]

rows = []
for run in sys.argv[1:]:
    files = sorted(Path("runs/rig_points", run).glob("*/predictions.parquet"))
    made = pd.concat([pd.read_parquet(file) for file in files])
    both = labels.merge(
        made, on=["image_id", "keypoint"], suffixes=("", "_model"), how="left"
    )
    apart = np.hypot(both.x - both.x_model, both.y - both.y_model) / both.body_length
    both = both.assign(right=apart <= NEAR, apart=apart, sure=both.confidence >= SURE)
    for rig in [*sorted(both.environment.unique()), "all"]:
        of_rig = both if rig == "all" else both[both.environment == rig]
        for point in POINTS:
            part = of_rig[of_rig.keypoint == point]
            rows.append(
                {
                    "run": run,
                    "rig": rig,
                    "point": point,
                    "labels": len(part),
                    "no_prediction": int(part.x_model.isna().sum()),
                    "right": int(part.right.sum()),
                    "sure": int(part.sure.sum()),
                    "sure_right": int((part.sure & part.right).sum()),
                    "median_apart": part.apart.median(),
                }
            )
table = pd.DataFrame(rows)
table.to_csv(root / "models.csv", index=False)
print(table[table.rig == "all"].drop(columns="rig").round(3).to_string(index=False))
