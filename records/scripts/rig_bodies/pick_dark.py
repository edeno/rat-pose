"""Pick moments in which the model does not find both lights: are they hidden?

usage: pick_dark.py NAME SEED N   (from the repository, PYTHONPATH=src)

pick_hard.py only takes frames with both lights found. This takes, from the clips of
runs/mining (predictions of disagree.py), moments in which the rat is found but one or
both of its lights are not (confidence under 0.5): N of each rig at random, spread over
the clips, at least five seconds apart. Rats that wear one light, seen by a light that is
never found in a clip, are left out. Prints how common such moments are, and writes
runs/rig_bodies/NAME.csv for make_batch.py's pictures option.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

LIGHTS, SURE, APART, FOUND = ["greenLED", "redLED_C"], 0.5, 150, 0.5
name, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seen = Path("runs/disagree")
made = pd.read_parquet(seen / "clips-body_without_back.parquet")
made = made[made.keypoint.isin(LIGHTS)]
wide = made.pivot(index="image_id", columns="keypoint")
clips = pd.read_parquet(seen / "clips.parquet").set_index("image_id").loc[wide.index]
rooms = pd.read_parquet("data-final/images.parquet").groupby("video")
clips = clips.join(rooms[["animal", "environment", "split"]].first(), on="video")
sure = wide["confidence"] >= SURE
box = wide.xs("greenLED", axis=1, level=1)
clips["x"] = wide["x"].where(sure).mean(axis=1).fillna(box.box_x + box.box_w / 2)
clips["y"] = wide["y"].where(sure).mean(axis=1).fillna(box.box_y + box.box_h / 2)
clips["missing"] = 2 - sure.sum(axis=1)
clips["file"] = [f"runs/mining/{video}.mp4" for video in clips.video]
both_worn = sure.groupby(clips.video).mean().min(axis=1) > 0.2
clips = clips[clips.video.map(both_worn) & (box.box_score >= FOUND)]
clips = clips[~clips.split.isin(["val", "test_new_animal"])]
share = clips.groupby("environment").missing.agg(
    frames="size", one=lambda m: (m == 1).mean(), both=lambda m: (m == 2).mean()
)
print(share.round(3))
rng = np.random.default_rng(seed)
picked: list[pd.DataFrame] = []
for _, rows in clips[clips.missing > 0].groupby("environment"):
    order = rows.iloc[rng.permutation(len(rows))]
    order = order.assign(turn=order.groupby("video").cumcount())
    taken: list = []
    for row in order.sort_values("turn", kind="stable").itertuples():
        near = [t for t in taken if t.video == row.video]
        if len(taken) < n and all(abs(t.frame - row.frame) >= APART for t in near):
            taken.append(row)
    picked.append(rows.loc[[t.Index for t in taken]])
table = pd.concat(picked).rename(columns={"video": "recording"})
columns = ["file", "recording", "frame", "animal", "environment", "x", "y", "missing"]
table[columns].to_csv(f"runs/rig_bodies/{name}.csv", index=False)
print(
    table.groupby(["environment", "missing"]).agg(
        {"frame": "size", "animal": "nunique"}
    )
)
