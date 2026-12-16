"""Add the 13 frames checked for wrong names to ``src/rat_pose/label_corrections.csv``.

Compares with the labels in ``data/points.parquet``, not with the drafted fixes.
"""

import json

import numpy as np
import pandas as pd

from rat_pose.drafting import Crop

SAME = 1.0  # pixels in the frame
TABLE = "src/rat_pose/label_corrections.csv"
key = json.load(open("runs/checking/names-01-key.json"))
draft = json.load(open("runs/checking/names-01-draft.json"))["frames"]
checked = json.load(open("runs/checking/names-01-checked.json"))["frames"]
points = pd.read_parquet("data/points.parquet")
images = pd.read_parquet("data/images.parquet").set_index("image_id")
rows = []
for name, k in key.items():
    crop = Crop(k["x"], k["y"], k["side"], k["size"])
    now = points[(points.image_id == k["image_id"]) & (points.state == "placed")]
    now = now.set_index("keypoint")
    print(f"== {name}  {images.split[k['image_id']]}  {images.animal[k['image_id']]}")
    for keypoint in dict.fromkeys([*now.index, *draft[name], *checked[name]]):
        new = checked[name].get(keypoint, {"state": "hidden"})
        old = draft[name].get(keypoint, {"state": "hidden"})
        if new["state"] == "placed":
            xy = crop.to_image(np.array([[new["x"], new["y"]]]))[0]
            if old["state"] != "placed":
                print("   person added", keypoint)
            else:
                was = crop.to_image(np.array([[old["x"], old["y"]]]))[0]
                if np.hypot(*(xy - was)) >= SAME:
                    print(
                        "   person moved",
                        keypoint,
                        np.hypot(*(xy - was)).round(1),
                        "px",
                    )
            if keypoint in now.index:
                if np.hypot(*(xy - now.loc[keypoint, ["x", "y"]].astype(float))) < SAME:
                    continue
            rows.append((k["image_id"], keypoint, *xy.round(2)))
        else:
            if old["state"] == "placed":
                print("   person removed", keypoint)
            if keypoint in now.index:
                rows.append((k["image_id"], keypoint, None, None))
new = pd.DataFrame(rows, columns=["image_id", "keypoint", "x", "y"])
print(len(new), "changes;", new.x.isna().sum(), "removed")
print(
    new.assign(split=new.image_id.map(images.split))
    .groupby("split")
    .image_id.agg(["size", "nunique"])
)
table = pd.read_csv(TABLE)
print("already corrected frames:", set(new.image_id) & set(table.image_id))
pd.concat([table, new]).to_csv(TABLE, index=False)
