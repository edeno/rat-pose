"""Is a point's error in a rig the model has not seen a constant shift, or scatter?

usage: point_shift.py   (from the repository, PYTHONPATH=src)

For the stored predictions of runs/rig_points in each left-out rig: the median offset of
each point from its label along the body (lights to tail base, + toward the tail) and
across it, in body lengths, for the rig and for each rat, and the share within a tenth
as scored, with the rig's offset removed, and with each rat's removed. A constant offset
means the labels of that rig or rat mark another spot than the training labels do.
Writes runs/rig_points/point_shift.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.build import read_dataset
from rat_pose.report import common_points, score_run, scoring_images
from rat_pose.splits import TEST

data, root = Path("data-final"), Path("runs/rig_points")
images, points, _ = read_dataset(data)
held = scoring_images(images[images.split.isin(TEST)], load_adaptation_videos(), set())
label = (
    points[points.state == "placed"]
    .set_index(["image_id", "keypoint"])[["x", "y"]]
    .rename(columns={"x": "lx", "y": "ly"})
)
out = []
for run, rig in [
    ("final_both+without_fork-track", "fork-track"),
    ("final_both+without_maze", "maze"),
    ("final_both+without_hexmaze", "hexmaze"),
    ("without_fork-track+without_fork-track", "fork-track"),
    ("without_maze+without_maze", "maze"),
]:
    part = held[held.environment == rig]
    s = common_points(
        score_run(root / run / rig, data, part, hide_blanks=True, checked_leds=True)
    )
    s = s[s.placed]
    made = pd.read_parquet(root / run / rig / "predictions.parquet")
    wide = made.pivot_table(
        index="image_id", columns="keypoint", values=["x", "y"], aggfunc="first"
    )
    head = np.stack(
        [
            (wide["x"]["greenLED"] + wide["x"]["redLED_C"]) / 2,
            (wide["y"]["greenLED"] + wide["y"]["redLED_C"]) / 2,
        ],
        1,
    )
    axis = np.stack([wide["x"]["tailBase"], wide["y"]["tailBase"]], 1) - head
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    axis = pd.DataFrame(axis, index=wide.index, columns=["ax", "ay"])
    s = s.join(
        made.drop_duplicates(["image_id", "keypoint"]).set_index(
            ["image_id", "keypoint"]
        )[["x", "y"]],
        on=["image_id", "keypoint"],
    )
    s = s.join(label, on=["image_id", "keypoint"]).join(axis, on="image_id")
    dx, dy = s.x - s.lx, s.y - s.ly
    dist = np.hypot(dx, dy)
    body = dist / s.error.where(s.error > 0)
    s["along"] = (dx * s.ax + dy * s.ay) / body  # + is toward the tail
    s["across"] = (-dx * s.ay + dy * s.ax) / body
    s = s.dropna(subset=["along", "across"])
    for point, g in s.groupby("keypoint"):
        near = g[g.error < 0.5]  # leave out frames where the rat was missed
        a, c = near.along.median(), near.across.median()
        left = np.hypot(g.along - a, g.across - c)
        per = near.groupby("animal")[["along", "across"]].median()
        left_rat = np.hypot(
            g.along - g.animal.map(per.along), g.across - g.animal.map(per.across)
        )
        out.append(
            dict(
                run=run.split("+")[0],
                rig=rig,
                point=point,
                n=len(g),
                rats=g.animal.nunique(),
                within=(g.error <= 0.1).mean() * 100,
                shift_along=a,
                shift_across=c,
                spread=np.hypot(near.along - a, near.across - c).median(),
                within_unshifted=(left <= 0.1).mean() * 100,
                within_unshifted_by_rat=(left_rat <= 0.1).mean() * 100,
                rat_shifts=" ".join(f"{v:+.2f}" for v in per.along),
            )
        )
t = pd.DataFrame(out)
t.to_csv(root / "point_shift.csv", index=False)
pd.set_option("display.width", 250)
print(t.round(2).to_string(index=False))
