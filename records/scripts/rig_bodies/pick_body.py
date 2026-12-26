"""Pick frames whose lights people labelled, for agents to add the body to.

usage: pick_body.py NAME SEED RIG:N,RIG:N...   (from the repository, PYTHONPATH=src)

SLEAP learns only from frames in which every point is placed or marked hidden, and most
frames have the lights and the tail base alone. Takes N random frames a rig in which
people placed both lights, with rats and then videos in turn. No frame of an earlier
batch, of a rat or day kept for scoring (split.py), or excluded from the dataset is
taken. Writes runs/rig_bodies/NAME.csv, and NAME-base.csv with the frames whose tail
base nobody placed, for make_batch.py ids=. ``none`` names the frames without a rig.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from split import held_out

from rat_pose.build import read_dataset

LIGHTS = ["greenLED", "redLED_C"]
root = Path("runs/rig_bodies")
name, seed = sys.argv[1], int(sys.argv[2])
images, points, _ = read_dataset(Path("data-final"))
placed = points[points.state == "placed"]
lights = placed[placed.keypoint.isin(LIGHTS)].groupby("image_id")
middle = lights[["x", "y"]].mean()[lights.keypoint.nunique() == 2]
used = {
    frame["image_id"]
    for file in root.glob("*/key.json")
    for frame in json.loads(file.read_text()).values()
}
pool = images[~held_out(images) & (images.split != "excluded") & (images.width > 500)]
pool = pool[~pool.image_id.isin(used)].join(middle, on="image_id", how="inner")
pool = pool.assign(environment=pool.environment.fillna("none"))
pool = pool.sample(frac=1, random_state=seed)
picked = []
for rig, n in (part.split(":") for part in sys.argv[3].split(",")):
    part = pool[pool.environment == rig]
    turn = part.groupby("video").cumcount()
    part = part.assign(turn=turn).sort_values("turn", kind="stable")
    part = part.assign(rat_turn=part.groupby("animal").cumcount())
    picked.append(part.sort_values("rat_turn", kind="stable").head(int(n)))
picked = pd.concat(picked)
base = picked.image_id.isin(placed.image_id[placed.keypoint == "tailBase"])
for ending, table in (("", picked[base]), ("-base", picked[~base])):
    table[["image_id", "x", "y"]].to_csv(root / f"{name}{ending}.csv", index=False)
    print(f"{name}{ending}: {len(table)}")
shown = picked.assign(base=base).groupby("environment")
print(
    shown.agg(
        frames=("video", "size"),
        rats=("animal", "nunique"),
        videos=("video", "nunique"),
        tail_base=("base", "sum"),
    )
)
print(picked.split.value_counts().to_dict(), picked.animal.nunique(), "rats")
