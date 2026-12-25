"""How much of a body point's error against Claude's labels is a steady offset.

usage: body_offset.py RIG RUN [RUN ...]   (from the repository, PYTHONPATH=src)

For epoch 30 of each pose run scored behind the finder of without_fork-track
(rig_points.py), against the labels of body_test.py in RIG: each group's median place
along the line from the lights to people's tail base and across it, the model's median
shift from the label, and the share within a tenth of a body length as scored and with
each point's median shift taken out. SIDE=held as in body_test.py.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.build import read_dataset

sys.path.insert(0, "records/scripts/rig_bodies")
from split import HELD_OUT_RATS

GROUPS = {
    "hindJointL": "hips",
    "hindJointR": "hips",
    "spine1": "spine",
    "spine2": "spine",
}
rig, runs = sys.argv[1], sys.argv[2:]
root = Path("runs/rig_bodies")
points = read_dataset(Path("data-final"))[1]
known = points[points.state == "placed"].pivot_table(
    index="image_id", columns="keypoint", values=["x", "y"]
)
pairs = pd.concat([pd.read_csv(file) for file in sorted(root.glob("*/pairs.csv"))])
agreed = pairs[
    (pairs.state_a == "placed") & (pairs.state_b == "placed") & (pairs.a_b <= 0.1)
]
agreed = agreed.assign(x=(agreed.x_a + agreed.x_b) / 2, y=(agreed.y_a + agreed.y_b) / 2)
single = pd.concat([pd.read_csv(file) for file in sorted(root.glob("*/labels.csv"))])
keep = ["image_id", "keypoint", "animal", "environment", "body_length", "x", "y"]
labels = pd.concat([agreed[keep], single.loc[single.state == "placed", keep]])
labels = labels[(labels.environment == rig) & labels.keypoint.isin(GROUPS)]
if os.environ.get("SIDE") == "held":
    labels = labels[labels.animal.isin(HELD_OUT_RATS[rig])]
labels = labels[labels.image_id.isin(known["x"]["tailBase"].dropna().index)]


def place(
    table: pd.DataFrame, x: str, y: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places along and across the body line, and that line's length in body lengths."""
    k = known.loc[table.image_id]
    leds = np.stack([np.c_[k["x"][c], k["y"][c]] for c in ("greenLED", "redLED_C")])
    led = np.nanmean(leds, axis=0)
    axis = np.c_[k["x"]["tailBase"], k["y"]["tailBase"]] - led
    length = np.linalg.norm(axis, axis=1)
    unit = axis / length[:, None]
    d = table[[x, y]].to_numpy() - led
    along, across = (
        (d * unit).sum(1) / length,
        (-d[:, 0] * unit[:, 1] + d[:, 1] * unit[:, 0]) / length,
    )
    return along, across, length / table.body_length.to_numpy()


rows = []
for run in runs:
    file = Path(
        "runs/rig_points", f"{run}+without_fork-track", rig, "predictions.parquet"
    )
    found = pd.read_parquet(file)[["image_id", "keypoint", "x", "y", "confidence"]]
    both = labels.merge(found, on=["image_id", "keypoint"], suffixes=("", "_model"))
    along, across, ratio = place(both, "x", "y")
    along_m, across_m, _ = place(both, "x_model", "y_model")
    both = both.assign(
        along=along,
        along_model=along_m,
        d_along=along_m - along,
        d_across=across_m - across,
        ratio=ratio,
    )
    centred = both[["d_along", "d_across"]] - both.groupby("keypoint")[
        ["d_along", "d_across"]
    ].transform("median")
    both["off"] = np.hypot(both.d_along, both.d_across) * both.ratio
    both["off_centred"] = np.hypot(centred.d_along, centred.d_across) * both.ratio
    for group, part in both.groupby(both.keypoint.map(GROUPS)):
        rows.append(
            {
                "run": run,
                "points": group,
                "labels": len(part),
                "label_along": part.along.median(),
                "model_along": part.along_model.median(),
                "shift_along": part.d_along.median(),
                "right": (part.off <= 0.1).mean() * 100,
                "right_shift_out": (part.off_centred <= 0.1).mean() * 100,
                "sure": (part.confidence >= 0.5).mean() * 100,
            }
        )
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(2).to_string(index=False))
