"""Error of whole-image models on frames they trained on, to set beside the final test.

usage: train_error.py RUN...   (from the repository, PYTHONPATH=src, one GPU)

300 training frames that Claude labelled, the same for every run and drawn from frames
that all of them trained on. Padding fixed at the top left; errors in body lengths;
right is within a tenth of a body length at a confidence of 0.5 or more.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import rat_pose.predict as P
from rat_pose.train import saved_version

P.add_margin = lambda runner: None  # as plain DeepLabCut
PART = {"greenLED": "lights", "redLED_C": "lights", "hindJointL": "hips"}
PART |= {"hindJointR": "hips", "tailBase": "tail base", "tailTip": "tail tip"}


def trained_on(run: str) -> pd.DataFrame:
    """The points the run trained on, one row each."""
    d = json.loads(
        (Path("runs/shared") / run / "whole/annotations/train.json").read_text()
    )
    names = d["categories"][0]["keypoints"]
    path = {i["id"]: i["file_name"] for i in d["images"]}
    paths = [path[a["image_id"]] for a in d["annotations"]]
    xyv = np.array([a["keypoints"] for a in d["annotations"]]).reshape(
        -1, len(names), 3
    )
    t = pd.DataFrame(xyv.reshape(-1, 3), columns=["x", "y", "v"])
    t["path"], t["keypoint"] = np.repeat(paths, len(names)), np.tile(names, len(paths))
    t = t[(t.v > 0) & t.keypoint.isin(PART)]
    t["image_id"] = t.path.map(lambda p: Path(p).stem)
    # Some runs trained on a copy on another machine. Added pictures are left out.
    t["path"] = "data-next/images/" + t.image_id + ".png"
    return t.drop_duplicates(["image_id", "keypoint"])


runs = sys.argv[1:]
length = pd.read_csv("runs/rig_bodies/full-01/train_labels.csv")
length = length.drop_duplicates("image_id").set_index("image_id").body_length.dropna()
points = {run: trained_on(run) for run in runs}
common = set(length.index)
for table in points.values():
    common &= set(table.image_id)
common = [i for i in common if Path(f"data-next/images/{i}.png").exists()]
chosen = pd.Series(sorted(common)).sample(300, random_state=0)
rows = []
for run in runs:
    labels = points[run][points[run].image_id.isin(chosen)]
    frames = labels.drop_duplicates("image_id")
    part = Path("runs/shared") / run / "whole"
    runner, settings = P.open_whole(
        part / "train/pytorch_config.yaml", saved_version(part, 30), "cuda:0", 1
    )
    made = runner.inference(images=frames.path.tolist())
    made = P.to_table(
        dict(zip(frames.path, made, strict=True)),
        dict(zip(frames.path, frames.image_id, strict=True)),
        P.model_points(settings),
        run,
    )
    both = labels.merge(
        made[["image_id", "keypoint", "x", "y", "confidence"]],
        on=["image_id", "keypoint"],
        suffixes=("", "_m"),
        validate="one_to_one",
    )
    both["off"] = np.hypot(both.x - both.x_m, both.y - both.y_m)
    both["off"] /= both.image_id.map(length)
    both["right"] = (both.off <= 0.1) & (both.confidence >= 0.5)
    for name, d in both.groupby(both.keypoint.map(PART)):
        q = d.off.quantile([0.5, 0.95])
        rows.append((name, run, len(d), q[0.5], q[0.95], d.right.mean()))
print(len(common), "frames in common")
table = pd.DataFrame(rows, columns=["part", "run", "n", "median", "p95", "right"])
print(table.sort_values(["part", "run"]).round(3).to_string(index=False))
