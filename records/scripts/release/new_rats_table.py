"""The test rats with 0, 10 and 50 labelled frames, beside the baselines.

usage: new_rats_table.py RUNS BASE

Usable at 5% wrong, in %, mean over the picks of frames. ``lab`` is the best lab model
for that point, chosen on these same frames, and ``one rat`` a model trained on that
many frames of the rat alone (docs/baselines.md).
"""

import re
import sys
from pathlib import Path

import pandas as pd

from rat_pose.keypoints import canonical_name

runs, base = Path(sys.argv[1]), sys.argv[2]
keys = ["animal", "environment", "keypoint"]
old = pd.read_csv(runs / "new_animals.csv")
old["keypoint"] = old.keypoint.map(canonical_name)
alone = old.model == "one animal"
columns = {
    "points": old.groupby(keys).points.max(),
    "lab": old[~alone].groupby(keys).usable_5.max(),
}
for frames, part in old[alone & old.frames.isin([10, 50])].groupby("frames"):
    columns[f"one rat {frames:.0f}"] = part.groupby(keys).usable_5.mean()
rows = []
for file in sorted((runs / "adapted").glob(f"{base}_*/scores.csv")):
    name = re.match(
        rf"{base}_(?P<animal>[a-z]+\d*)_n(?P<frames>\d+)_s", file.parent.name
    )
    rows.append(pd.read_csv(file).assign(**name.groupdict()))
ours = pd.concat(rows).astype({"frames": int})
ours = ours[ours.animal.isin(old.animal)]  # other rats were adapted for other tests
for frames, part in ours.groupby("frames"):
    columns[f"shared {frames}"] = part.groupby(keys).usable_5.mean()
table = pd.DataFrame(columns).dropna(subset=["shared 0"])
table.iloc[:, 1:] *= 100
pd.set_option("display.width", 200)
print(table.round(0).to_string(na_rep="-"))
print(table.iloc[:, 1:].mean().round(1).to_string())
