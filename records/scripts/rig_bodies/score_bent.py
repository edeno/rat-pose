"""Score tracks of whole recordings against the labels of doubled-over rats.

usage: score_bent.py FOLDER...   (from the repository)

FOLDER is one of runs/tracks (a pose model behind a rat finder). A point is usable when
it lies within a tenth of a body length of the place two labellers agreed on
(runs/rig_bodies/bent-score/agreed.csv, never trained) at confidence 0.5 or more; far
counts the confident points more than 0.3 away, most of them on the wrong side.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BATCH = Path("runs/rig_bodies/bent-score")
key = pd.DataFrame(json.loads((BATCH / "key.json").read_text()).values())
key = key.drop_duplicates("image_id")[["image_id", "recording", "frame"]]
labels = pd.read_csv(BATCH / "agreed.csv").merge(key, validate="many_to_one")
rows = []
for folder in sys.argv[1:]:
    tracks = [
        pd.read_parquet(Path("runs/tracks") / folder / f"{recording}.parquet")
        .rename(columns={"image_id": "frame"})
        .assign(recording=recording)
        for recording in labels.recording.unique()
    ]
    columns = ["recording", "frame", "keypoint", "x", "y", "confidence"]
    both = labels.merge(
        pd.concat(tracks)[columns],
        on=["recording", "frame", "keypoint"],
        how="left",
        suffixes=("", "_model"),
        validate="one_to_one",
    )
    apart = np.hypot(both.x - both.x_model, both.y - both.y_model) / both.body_length
    sure = both.confidence_model >= 0.5
    both = both.assign(usable=sure & (apart <= 0.1), far=sure & (apart > 0.3))
    counts = both.groupby("keypoint")[["usable", "far"]].sum()
    for keypoint, n in labels.keypoint.value_counts().items():
        usable, far = counts.loc[keypoint]
        rows.append((folder, f"{keypoint}/{n}", f"{usable} ({far} far)"))
table = pd.DataFrame(rows, columns=["tracks", "point", "usable"])
pd.set_option("display.width", 250)
print(table.pivot(index="tracks", columns="point", values="usable").to_string())
