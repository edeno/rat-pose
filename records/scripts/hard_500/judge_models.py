"""How well would each source have drafted the checked frames? Distances in body lengths."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.added import load_added

SURE = {"practice_vary": 0.6, "practice_vary_room": 0.6, "lab": 0.9}
REAR = ["hindJointL", "hindJointR", "tailBase", "tailMid", "tailTip"]
checked = load_added()
body = {}
moments = pd.read_csv("runs/mining/moments.csv").set_index(["video", "frame"]).body
for file in Path("runs/checking").glob("rear-*-key.json"):
    for k in json.loads(file.read_text()).values():
        body[k["image_id"]] = float(np.ravel(moments.loc[(k["video"], k["frame"])])[0])
rows = []
for run, sure in SURE.items():
    if run == "lab":
        continue
    found = pd.read_parquet(f"runs/checking/models/{run}.parquet")
    t = checked.merge(found, on=["image_id", "keypoint"], suffixes=("", "_model"))
    t["far"] = np.hypot(t.x - t.x_model, t.y - t.y_model) / t.image_id.map(body)
    t["shown"] = t.confidence >= sure
    t["part"] = np.where(t.keypoint.isin(REAR), t.keypoint.str[:5], "head")
    t["rear"] = t.keypoint.isin(REAR)
    for part, p in [("all rear and tail", t[t.rear]), *t[t.rear].groupby("keypoint")]:
        seen, hidden = p[p.state == "placed"], p[p.state == "hidden"]
        rows.append(
            {
                "run": run,
                "part": part,
                "placed": len(seen),
                "right": int((seen.shown & (seen.far <= 0.1)).sum()),
                "wrong": int((seen.shown & (seen.far > 0.25)).sum()),
                "silent": int((~seen.shown).sum()),
                "hidden": len(hidden),
                "shown though hidden": int(hidden.shown.sum()),
            }
        )
print(pd.DataFrame(rows).to_string(index=False))
