"""Points and rat finder in the test rigs, for any pair of pose model and finder.

usage: rig_points.py POSE_RUN[:EPOCH] FINDER_RUN[:EPOCH] RIG...

The test-rig frames of each RIG are predicted with POSE_RUN's pose model (epoch 30
unless given) behind FINDER_RUN's finder (epoch 10 unless given) and scored as the test
scores are:
usable at 5% wrong over the points labelled often enough, with the threshold set on
that rig's frames, and how often the box holds the rat. The scores of these rigs have
been seen, so every figure from here is after the fact.

Writes runs/rig_points/POSE_RUN[-EPOCH]+FINDER_RUN[-EPOCH]/RIG/predictions.parquet and
scores.csv beside the rig folders.
"""

import sys
from pathlib import Path

import pandas as pd

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong, right_animal_rate
from rat_pose.predict import run_shared
from rat_pose.report import common_points, score_run, scoring_images
from rat_pose.scene import scene_images
from rat_pose.splits import TEST
from rat_pose.train import saved_version

pose_run, finder_run, rigs = sys.argv[1], sys.argv[2], sys.argv[3:]
pose_run, _, pose_epoch = pose_run.partition(":")
finder_run, _, epoch = finder_run.partition(":")
pose_epoch, epoch = int(pose_epoch or 30), int(epoch or 10)
data, shared = Path("data-final"), Path("runs/shared")
images, points, _ = read_dataset(data)
held = scoring_images(images[images.split.isin(TEST)], load_adaptation_videos(), set())
config = shared / pose_run / "pose/train/pytorch_config.yaml"
pose = saved_version(shared / pose_run / "pose", pose_epoch)
finder = saved_version(shared / finder_run / "detector", epoch)
name = pose_run + (f"-{pose_epoch}" if pose_epoch != 30 else "")
name += f"+{finder_run}" + (f"-{epoch}" if epoch != 10 else "")
rows = []
for rig in rigs:
    part = held[held.environment == rig]
    out = Path("runs/rig_points") / name / rig
    if not (out / "predictions.parquet").exists():
        out.mkdir(parents=True, exist_ok=True)
        made = run_shared(scene_images(part, data), config, pose, finder, "cuda:0")
        made.to_parquet(out / "predictions.parquet")
    made = pd.read_parquet(out / "predictions.parquet")
    scored = common_points(
        score_run(out, data, part, hide_blanks=True, checked_leds=True)
    )
    by_rat = {
        rat: right_animal_rate(made, points, frames)
        for rat, frames in part.groupby("animal")
    }
    rows.append(
        {
            "pose": pose_run,
            "pose_epoch": pose_epoch,
            "finder": finder_run,
            "finder_epoch": epoch,
            "rig": rig,
            "frames": scored.image_id.nunique(),
            "usable_at_5": match_rate_at_wrong(scored, 0.05).usable,
            "rat_found": right_animal_rate(made, points, part),
            "worst_rat_found": min(by_rat.values()),
        }
    )
    print(rows[-1], flush=True)
table = pd.DataFrame(rows)
path = Path("runs/rig_points") / name / "scores.csv"
if path.exists():
    old = pd.read_csv(path)
    table = pd.concat([old[~old.rig.isin(table.rig)], table])
table.to_csv(path, index=False)
