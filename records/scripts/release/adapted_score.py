"""Score the results of ``rat-pose track`` on one recording of the final test.

usage: adapted_score.py RECORDING TRACK_FOLDER...   (from the repository)

Prints, for each folder, usable (within 0.1 body lengths at confidence 0.5) of the
agreed labels by point, as rig_bodies/score_held.py does for the models themselves.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HIPS = ["hindJointL", "hindJointR"]
recording, folders = sys.argv[1], sys.argv[2:]
found = []
for batch in ("final-body", "final-rings", "final-rings-2"):
    folder = Path("runs/rig_bodies", batch)
    key = pd.DataFrame(json.loads((folder / "key.json").read_text()).values())
    key = key[key.recording == recording].drop_duplicates("image_id")
    labels = pd.read_csv(folder / "agreed.csv")[
        ["image_id", "keypoint", "state", "x", "y"]
    ].merge(key[["image_id", "frame", "body_length"]], on="image_id")
    found.append(labels[labels.state == "placed"])
labels = pd.concat(found)
rows = {}
for folder in map(Path, folders):
    skip = ("_filtered.h5",)
    (file,) = [f for f in folder.glob(f"{recording}*.h5") if not f.name.endswith(skip)]
    made = pd.read_hdf(file).droplevel("scorer", axis=1)
    at = [made.loc[f, p] for f, p in zip(labels.frame, labels.keypoint, strict=True)]
    at = pd.DataFrame(at).reset_index(drop=True)
    apart = np.hypot(at.x - labels.x.to_numpy(), at.y - labels.y.to_numpy())
    near = apart / labels.body_length.to_numpy() <= 0.1
    point = labels.keypoint.replace(dict.fromkeys(HIPS, "hips")).to_numpy()
    usable = (near & (at.likelihood >= 0.5)).groupby(point).sum()
    rows[folder.name] = (
        usable.astype(str) + "/" + pd.Series(point).value_counts().astype(str)
    )
    rows[folder.name]["near, any confidence"] = f"{near.sum()}/{len(near)}"
print(pd.DataFrame(rows).T.to_string())
