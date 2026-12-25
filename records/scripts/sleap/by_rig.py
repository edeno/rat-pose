"""A SLEAP score on the new rigs, rig by rig, beside the scored DeepLabCut model.

usage: by_rig.py LABELS NAME...

Reads the predictions score.py wrote (runs/sleap/LABELS/scores/NAME/test_new_rig) and
scores each rig's frames as score.py scores the split: usable at 5% wrong over the
model's points, with the threshold set on that rig's frames, and the share of frames
with any point. The new rigs have been looked at, so every figure is after the fact.
Writes runs/sleap/LABELS/scores/by_rig.csv.
"""

import sys
from pathlib import Path

import pandas as pd

from rat_pose.metrics import match_rate_at_wrong
from rat_pose.report import common_points, score_run

labels, names = sys.argv[1], sys.argv[2:]
data, folder = Path("data-final"), Path("runs/sleap") / labels
held = pd.read_parquet(folder / "test_new_rig.parquet")
runs = {name: folder / "scores" / name / "test_new_rig" for name in names}
points = pd.read_parquet(runs[names[0]] / "predictions.parquet").keypoint.unique()
runs["final_both"] = Path("runs/shared/final_both/test/pose030_finder010_room")
rows = []
for rig, part in held.groupby("environment"):
    for name, run in runs.items():
        made = pd.read_parquet(run / "predictions.parquet")
        made = made[made.image_id.isin(part.image_id) & made.keypoint.isin(points)]
        scored = common_points(score_run(run, data, part))
        scored = scored[scored.keypoint.isin(points)]
        rows.append(
            {
                "rig": rig,
                "model": name,
                "frames": len(part),
                "usable_at_5_wrong": match_rate_at_wrong(scored, 0.05).usable,
                "any_point": made.groupby("image_id")
                .x.apply(lambda x: x.notna().any())
                .mean(),
            }
        )
table = pd.DataFrame(rows)
table.to_csv(folder / "scores" / "by_rig.csv", index=False)
print(table.round(3).to_string(index=False))
