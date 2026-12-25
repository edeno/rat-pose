"""Do labellers given only the written guide put a point where people did?

usage: people_check.py BATCH   (from the repository, PYTHONPATH=src)

BATCH is a two-labeller batch collected by collect_pairs.py whose frames carry people's
labels of some of the points asked (which the labellers were not shown). Prints, by
point, over the points both labellers placed within a tenth of a body length of each
other: how far their mean lies from people's label (median, and the share within a
tenth of a body length), and the median place along and across the line from the lights
to people's tail base of theirs and of people's on the same frames.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.build import read_dataset

batch = Path("runs/rig_bodies") / sys.argv[1]
pairs = pd.read_csv(batch / "pairs.csv")
points = read_dataset(Path("data-final"))[1]
placed = points[points.state == "placed"]
people = placed.set_index(["image_id", "keypoint"])[["x", "y"]].add_suffix("_people")
both = pairs[pairs.agree].join(people, on=["image_id", "keypoint"], how="inner")
both["x"], both["y"] = (both.x_a + both.x_b) / 2, (both.y_a + both.y_b) / 2
both["apart"] = np.hypot(both.x - both.x_people, both.y - both.y_people)
both["apart"] /= both.body_length

wide = placed.pivot_table(index="image_id", columns="keypoint", values=["x", "y"])
wide = wide.loc[both.image_id]
leds = np.stack([np.c_[wide["x"][k], wide["y"][k]] for k in ("greenLED", "redLED_C")])
led = np.nanmean(leds, axis=0)
axis = np.c_[wide["x"]["tailBase"], wide["y"]["tailBase"]] - led
length = np.linalg.norm(axis, axis=1)
unit = axis / length[:, None]
for who in ("", "_people"):
    d = both[[f"x{who}", f"y{who}"]].to_numpy() - led
    both[f"along{who}"] = (d * unit).sum(1) / length
    both[f"across{who}"] = (-d[:, 0] * unit[:, 1] + d[:, 1] * unit[:, 0]) / length
both["shift_along"] = both.along - both.along_people

pd.set_option("display.width", 250)
for by in (["keypoint"], ["environment", "keypoint"]):
    table = both.groupby(by).agg(
        points=("apart", "size"),
        median_apart=("apart", "median"),
        within_tenth=("apart", lambda v: (v <= 0.1).mean() * 100),
        along=("along", "median"),
        along_people=("along_people", "median"),
        shift_along=("shift_along", "median"),
        across=("across", "median"),
        across_people=("across_people", "median"),
    )
    print(table.round(2).to_string())
both.to_csv(batch / "against_people.csv", index=False)
