"""Turn the five checked frames into ``src/rat_pose/label_corrections.csv``."""

import json

import numpy as np
import pandas as pd

from rat_pose.drafting import Crop

key = json.load(open("runs/checking/val-01-key.json"))
draft = json.load(open("runs/checking/val-01-draft.json"))["frames"]
checked = json.load(open("runs/checking/val-01-checked.json"))["frames"]
rows = []
for name, k in key.items():
    crop = Crop(k["x"], k["y"], k["side"], k["size"])
    for keypoint, old in draft[name].items():
        new = checked[name].get(keypoint, {"state": "hidden"})
        if new["state"] == "placed":
            xy = np.array([[new["x"], new["y"]]])
            if (
                old["state"] == "placed"
                and np.hypot(*(xy[0] - [old["x"], old["y"]])) < 1
            ):
                continue
            x, y = crop.to_image(xy)[0].round(2)
            rows.append((k["image_id"], keypoint, x, y))
        elif old["state"] == "placed":
            rows.append((k["image_id"], keypoint, None, None))
# the misplaced right hip that the check was about was left where it was
rows.append((key["5-hindJointR"]["image_id"], "hindJointR", None, None))
# names in this frame were one point off: the old tail middle is at the tail base
for keypoint in ("tailMid", "tailTip"):
    rows.append((key["1-greenLED"]["image_id"], keypoint, None, None))
table = pd.DataFrame(rows, columns=["image_id", "keypoint", "x", "y"])
table.to_csv("src/rat_pose/label_corrections.csv", index=False)
print(table.to_string())
