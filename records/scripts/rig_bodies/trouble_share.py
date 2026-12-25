"""How often do two trainings of a recipe have trouble with the body, without labels?

usage: trouble_share.py RUN,RUN RUN,RUN ...      (from the repository,
       PYTHONPATH=src:records/scripts/rig_bodies)

Trouble is that of pick_hard.py, in the moments of the clips (disagree.py clips) of
training rats. Left out are the moments within five seconds of a labelled one, and
those where not every named training finds both lights, so that all pairs are judged on
the same frames. Prints, by rig, the percent of frames where a pair has trouble with the
body, where it parts by more than a tenth of a body length on a point both are sure of,
and where one of them is unsure of a hip or the tail base.
"""

import json
import sys

import numpy as np
import pandas as pd
from pick_hard import APART, LIGHTS, RAT, SCORING, SURE, images, root, seen, trouble

WHAT = ["body", "parted", "unsure"]
pairs = [text.split(",") for text in sys.argv[1:]]
rooms = images.groupby("video")[[*RAT, "split"]].first()
clips = pd.read_parquet(seen / "clips.parquet").set_index("image_id")
clips = clips.join(rooms, on="video")
clips = clips[~clips.split.isin(SCORING)]
clips = clips.dropna(subset="environment")  # no rig is known: no body length either
taken = [f for k in root.glob("*/key.json") for f in json.loads(k.read_text()).values()]
taken = {(f["recording"], f["frame"]) for f in taken if f.get("recording")}
bent = pd.read_csv(root / "bent/train.csv")
taken |= {
    (file.split("/")[-1][:-4], n) for file, n in zip(bent.file, bent.frame, strict=True)
}
near = np.zeros(len(clips), dtype=bool)
for video, frame in taken:
    near |= ((clips.video == video) & ((clips.frame - frame).abs() < APART)).to_numpy()
print("moments", len(clips), "near a labelled one", near.sum())
clips = clips[~near]
lit = pd.Series(True, index=clips.index)
for run in sum(pairs, []):
    table = pd.read_parquet(seen / f"clips-{run}.parquet")
    sure = table.pivot(index="image_id", columns="keypoint", values="confidence")
    lit &= (sure[LIGHTS] >= SURE).all(axis=1).reindex(clips.index)
print("both lights found by every training:", lit.sum(), "of", len(lit))
clips = clips[lit]
shares = {}
for pair in pairs:
    table = trouble("clips", clips, pair).astype(dict.fromkeys(WHAT, float))
    by_rig = table.groupby("environment")[WHAT].mean() * 100
    by_rig.loc["all"] = table[WHAT].mean() * 100
    shares["+".join(pair)] = by_rig
shares = pd.concat(shares, axis=1).round(1)
print(shares.assign(frames=clips.groupby("environment").size()).to_string())
