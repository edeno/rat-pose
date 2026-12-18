"""Add a checked batch to added_labels.csv, in pixels of the whole frame.

usage: save_checked.py NAME CHECKED_BY

A point that the person deleted is saved as hidden: nobody could see it there, so the model
should not place it either. A point that was never drafted nor added gets no row.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.added import COLUMNS
from rat_pose.drafting import Crop

name, person = sys.argv[1:]
folder, store = Path("runs/checking"), Path("src/rat_pose/added_labels.csv")
checked = json.loads((folder / f"{name}-checked.json").read_text())["frames"]
key = json.loads((folder / f"{name}-key.json").read_text())
rows = []
for frame, labels in checked.items():
    k = key[frame]
    crop = Crop(k["x"], k["y"], k["side"], k["size"])
    for point, label in sorted(labels.items()):
        x = y = None
        if label["state"] == "placed":
            x, y = crop.to_image(np.array([[label["x"], label["y"]]]))[0].round(2)
        kind = k["from"].get(point, "claude" if person == "claude" else "human")
        by = {
            "lab model": k["lab_track"],
            "shared model": k.get("model", "practice_vary"),
            "human": person,
        }
        rows.append(
            (k["image_id"], k["recording"], k["frame"], point, label["state"], x, y)
            + (by.get(kind, kind), kind, person)
        )
new = pd.DataFrame(rows, columns=COLUMNS)
old = pd.read_csv(store)
if set(new.image_id) & set(old.image_id):
    raise SystemExit("this batch is already saved")
pd.concat([old, new] if len(old) else [new]).to_csv(store, index=False)
print(
    new.groupby(["labeler_kind", "state"]).size().to_string(),
    len(new),
    new.image_id.nunique(),
)
