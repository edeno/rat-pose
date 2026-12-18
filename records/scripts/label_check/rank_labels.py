"""The training labels most likely to be wrong, from what judge_labels.py found.

usage: rank_labels.py FOLDER BLANK_LEDS.csv OUT.csv

A model votes against a label with the confidence it has in another place, over FAR body
lengths away. For a hidden or blank point it votes with the confidence that it is there.
"""

import sys

import numpy as np
import pandas as pd

FAR = 0.15
KEY = ["image_id", "keypoint"]

judged = pd.read_parquet(sys.argv[1])
blank = pd.read_csv(sys.argv[2])
judged = judged.merge(blank.assign(blank=True), on=KEY, how="left")
judged["kind"] = judged.state
judged.loc[judged.blank.notna(), "kind"] = "blank"
judged = judged.dropna(subset="kind")
there = judged.kind != "placed"
judged["against"] = np.where(there | (judged.error > FAR), judged.confidence, 0.0)
judged["unseen"] = judged.model_id.str.startswith("practice")
table = judged.groupby([*KEY, "kind"], as_index=False).agg(
    votes=("against", "mean"),
    agree=("against", lambda v: (v > 0.3).mean()),
    x=("x", "median"),
    y=("y", "median"),
    x_label=("x_label", "first"),
    y_label=("y_label", "first"),
    error=("error", "median"),
    length=("length", "first"),
    models=("model_id", "size"),
)
apart = judged.merge(table[[*KEY, "x", "y"]], on=KEY, suffixes=("", "_middle"))
far = np.hypot(apart.x - apart.x_middle, apart.y - apart.y_middle) / apart.length
spread = far.groupby([apart.image_id, apart.keypoint]).median().rename("spread")
table = table.merge(spread, left_on=KEY, right_index=True)
unseen = judged[judged.unseen].groupby(KEY).against.mean().rename("unseen_votes")
table = table.merge(unseen, left_on=KEY, right_index=True, how="left")
table = table.sort_values("votes", ascending=False)
table.to_csv(sys.argv[3], index=False)
for kind, part in table.groupby("kind"):
    print(
        kind, len(part), {v: int((part.votes > v).sum()) for v in (0.2, 0.4, 0.6, 0.8)}
    )
    print("  over 0.4:", part.keypoint[part.votes > 0.4].value_counts().to_dict())
