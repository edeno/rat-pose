"""The fork-track measures of the standard-set test, run by run and epoch by epoch.

usage: standard_test.py RUN [RUN ...]   (from the repository, PYTHONPATH=src)

RUN is a pose run trained without the fork track. Needs, for each saved epoch, its
fork-track predictions behind the finder of without_fork-track (rig_points.py) and on
the 600 frames of point_confidence.py behind the released finder. Prints and writes to
runs/rig_points/standard_test.csv, for each run and epoch: the hips' median confidence
and the share of frames at 0.5 or more, overall and for the rat with the least; the
hips' mean distance in body lengths to the labels two Claude labellers agree on, and
how many are within a tenth; and the lights, tail base and nose usable at confidence
0.5 and at 5% wrong.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong
from rat_pose.report import common_points, score_run, scoring_images, summarize_at
from rat_pose.splits import TEST

HIPS = ["hindJointL", "hindJointR"]
TAUGHT = ["greenLED", "redLED_C", "tailBase", "nose"]  # labelled there, in both sets
NEAR, SURE, EPOCHS = 0.1, 0.5, (6, 12, 18, 24, 30)

data, rig = Path("data-final"), "fork-track"
images = read_dataset(data)[0]
rat = images.set_index("image_id").animal
held = scoring_images(images[images.split.isin(TEST)], load_adaptation_videos(), set())
held = held[held.environment == rig]
pairs = pd.concat(
    [pd.read_csv(file) for file in sorted(Path("runs/rig_bodies").glob("*/pairs.csv"))]
)
agreed = pairs[
    (pairs.state_a == "placed")
    & (pairs.state_b == "placed")
    & (pairs.a_b <= NEAR)
    & (pairs.environment == rig)
    & pairs.keypoint.isin(HIPS)
]
agreed = agreed.assign(x=(agreed.x_a + agreed.x_b) / 2, y=(agreed.y_a + agreed.y_b) / 2)
agreed = agreed[["image_id", "keypoint", "body_length", "x", "y"]]

rows, apart = [], {}
for run in sys.argv[1:]:
    for epoch in EPOCHS:
        folder = run if epoch == 30 else f"{run}-{epoch}"
        scored_at = Path("runs/rig_points", f"{folder}+without_fork-track", rig)
        sample = Path("runs/hip_confidence", f"{run}-{epoch}+release", f"{rig}.parquet")
        if not (scored_at / "predictions.parquet").exists() or not sample.exists():
            continue
        made = pd.read_parquet(sample)
        hips = made[made.keypoint.isin(HIPS)].assign(rat=lambda t: t.image_id.map(rat))
        by_rat = hips.groupby("rat").confidence.agg(lambda c: (c >= SURE).mean())
        row = {
            "run": run,
            "epoch": epoch,
            "hip_median": hips.confidence.median(),
            "hip_sure": (hips.confidence >= SURE).mean() * 100,
            "hip_sure_least_rat": by_rat.min() * 100,
            "rats_under_half": int((by_rat < 0.5).sum()),
        }
        found = pd.read_parquet(scored_at / "predictions.parquet")
        both = agreed.merge(found, on=["image_id", "keypoint"], suffixes=("", "_model"))
        off = np.hypot(both.x - both.x_model, both.y - both.y_model) / both.body_length
        apart[run, epoch] = pd.Series(
            off.to_numpy(),
            index=pd.MultiIndex.from_frame(both[["image_id", "keypoint"]]),
        )
        row |= {"hip_off": off.mean(), "hips_right": int((off <= NEAR).sum())}
        row["hips"] = len(off)
        scored = common_points(
            score_run(scored_at, data, held, hide_blanks=True, checked_leds=True)
        )
        scored = scored[scored.keypoint.isin(TAUGHT)]
        fixed = summarize_at(scored, SURE, draws=1).set_index("keypoint").usable * 100
        row |= {f"{k}_at_half": fixed[k] for k in [*TAUGHT, "all"]}
        row["all_at_5_wrong"] = match_rate_at_wrong(scored, 0.05).usable * 100
        rows.append(row)
table = pd.DataFrame(rows)
table.to_csv("runs/rig_points/standard_test.csv", index=False)
pd.set_option("display.width", 250)
print(table.round(2).to_string(index=False))
first = sys.argv[1]
for run in sys.argv[2:]:
    for epoch in EPOCHS:
        if (run, epoch) in apart and (first, epoch) in apart:
            gap = (apart[run, epoch] - apart[first, epoch]).dropna()
            print(
                f"{run} minus {first}, epoch {epoch}: hip distance {gap.mean():+.3f}"
                f" body lengths over {len(gap)} hips, nearer in {(gap < 0).sum()}"
            )
