"""How often a rat finder finds the rat in each rig, by rat.

usage: leave_rig_out_score.py FINDER_RUN RIG...

For a finder trained by leave_rig_out.sh, give the rigs it did not see; for `release`,
which saw them all, the same rigs give the ceiling. Every labelled frame of a rig is
used, whatever its split, except the excluded ones. The pose model is that of
`release` and is not scored: the frames are in its training.
"""

import sys
from pathlib import Path

import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.metrics import right_animal_rate
from rat_pose.predict import run_shared
from rat_pose.scene import scene_images
from rat_pose.train import saved_version

run, rigs = sys.argv[1], sys.argv[2:]
data, shared = Path("data-final"), Path("runs/shared")
images, points, _ = read_dataset(data)
config = shared / "release/pose/train/pytorch_config.yaml"
pose = saved_version(shared / "release/pose", 30)
finder = saved_version(shared / run / "detector", 10)
rows = []
for rig in rigs:
    held = images[(images.environment == rig) & (images.split != "excluded")]
    out = Path("runs/leave_rig_out") / run / rig
    out.mkdir(parents=True)
    made = run_shared(scene_images(held, data), config, pose, finder, "cuda:0")
    made.to_parquet(out / "predictions.parquet")
    by_rat = {
        rat: right_animal_rate(made, points, frames)
        for rat, frames in held.groupby("animal")
    }
    rows.append(
        {
            "finder": run,
            "rig": rig,
            "frames": len(held),
            "rats": len(by_rat),
            "found": right_animal_rate(made, points, held),
            "worst_rat": min(by_rat.values()),
            "best_rat": max(by_rat.values()),
        }
    )
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(Path("runs/leave_rig_out") / run / "found.csv", index=False)
