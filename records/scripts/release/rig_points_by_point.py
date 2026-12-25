"""The scores of rig_points.py, point by point.

usage: rig_points_by_point.py RUN [RUN ...]   (from the repository, PYTHONPATH=src)

RUN is a folder of runs/rig_points (POSE+FINDER). The overall figure of rig_points.py is
a mean over the points labelled in a rig, so a rig with two good points and two bad ones
reads as 50%. This gives usable at 5% wrong for each point alone, each with its own
threshold, and how many labels it has; writes runs/rig_points/by_point.csv.
"""

import sys
from pathlib import Path

import pandas as pd

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong
from rat_pose.report import common_points, score_run, scoring_images
from rat_pose.splits import TEST

data, root = Path("data-final"), Path("runs/rig_points")
images = read_dataset(data)[0]
held = scoring_images(images[images.split.isin(TEST)], load_adaptation_videos(), set())
rows = []
for run in sys.argv[1:]:
    for made in sorted((root / run).glob("*/predictions.parquet")):
        rig = made.parent.name
        part = held[held.environment == rig]
        scored = common_points(
            score_run(made.parent, data, part, hide_blanks=True, checked_leds=True)
        )
        groups = [("all", scored), *scored.groupby("keypoint")]
        for point, of_point in groups:
            rows.append(
                {
                    "run": run,
                    "rig": rig,
                    "point": point,
                    "labels": len(of_point),
                    "usable_at_5": match_rate_at_wrong(of_point, 0.05).usable,
                }
            )
table = pd.DataFrame(rows)
table.to_csv(root / "by_point.csv", index=False)
wide = table.pivot(index=["rig", "run"], columns="point", values="usable_at_5") * 100
print(wide.round(1).to_string())
