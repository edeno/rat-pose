"""Score SLEAP models on the 13 rats of the final test.

usage: full_score.py MODEL_FOLDER...   (SLEAP's environment, from the repository,
       PYTHONPATH=src, on CUDA_VISIBLE_DEVICES)

A whole-frame model is one folder; a centre and a crop model are CENTRE+CROP.

As score_held.py scores DeepLabCut's: the points two labellers agreed on, right within a
tenth of a body length at a confidence of 0.5 or more. The best share over all
confidences is printed too, as SLEAP's confidence is on another scale.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sleap_io as sio

from rat_pose.sleap.predict import to_table

script = Path("records/scripts/rig_bodies/score_held.py")
known = {"__file__": str(script.resolve()), "__name__": "score_held"}
code = script.read_text().split("folders = [arg")[0]  # its labels, not its run
code = code.replace("from rat_pose.scene import scene_images\n", "")  # needs DeepLabCut
exec(code, known)
labels = pd.concat([known["held_labels"](b) for b in known["FINAL"]])
GROUPS = {
    "lights": known["LIGHTS"],
    "hips": known["HIPS"],
    "tail base": ["tailBase"],
    "tail tip": ["tailTip"],
}
frames, slp = pd.read_parquet("runs/sleap/unseen.parquet"), "runs/sleap/unseen.slp"
rows = []
for models in (arg.split("+") for arg in sys.argv[1:]):
    folder = Path(models[-1])
    out = folder / "unseen_predictions.slp"
    command = ["sleap-nn", "predict", "-i", slp, "-o", str(out)]
    command += ["--peak_threshold", "0.02"]
    for model in models:
        command += ["-m", model]
    command += ["--max_instances", "1"] if len(models) > 1 else []
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    made = to_table(sio.load_slp(str(out)), frames, folder.name)
    both = labels.merge(
        made[["image_id", "keypoint", "x", "y", "confidence"]],
        on=["image_id", "keypoint"],
        suffixes=("", "_model"),
        validate="one_to_one",
    )
    near = np.hypot(both.x - both.x_model, both.y - both.y_model) / both.body_length
    row = {"model": f"{folder.parents[1].name}/{folder.name}"}
    for name, points in GROUPS.items():
        part = both.keypoint.isin(points)
        right = part & (near <= 0.1)
        row[name] = f"{(right & (both.confidence >= 0.5)).sum()}/{part.sum()}"
        row[f"{name}, any"] = right.sum()
    rows.append(row)
    print(row, flush=True)
pd.DataFrame(rows).to_csv("runs/sleap/unseen_scores.csv", index=False)
