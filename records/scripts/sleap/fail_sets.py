"""Add the labelled failures (pick_failures.py) to SLEAP's training frames.

usage: fail_sets.py   (SLEAP's environment, from the repository, PYTHONPATH=src)

Writes runs/sleap/six_fail: the training frames of six_full and those of the batch
sleap-fail, and the validation frames of six_full. Where people placed a point it is
theirs, else the labeller's, hidden ones as hidden. A frame is left out if a point that
only the labeller placed is more than FAR body lengths from the sure one of
DeepLabCut's ``next``, or if it is in WRONG_BASE. Prints the counts.
"""

import shutil
from pathlib import Path

import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.sleap.labels import to_labels
from rat_pose.training_data import until_redefined

SIX = ["greenLED", "redLED_C", "tailBase", "tailTip", "hindJointL", "hindJointR"]
POINT = ["image_id", "keypoint"]
FAR = 0.15
WRONG_BASE = [36, 57]  # people's tail base on a light, and on the feeder
root, old = Path("runs/rig_bodies"), Path("runs/sleap/six_full")
out = Path("runs/sleap/six_fail")
images, points, _ = read_dataset(Path("data-next"))
made = pd.read_csv(root / "sleap-fail/labels.csv")
made = made[made.keypoint.isin(SIX)]
people = until_redefined(points[points.state == "placed"])
people = people[people.image_id.isin(made.image_id) & people.keypoint.isin(SIX)]
known = pd.MultiIndex.from_frame(people[POINT])
own = made[~pd.MultiIndex.from_frame(made[POINT]).isin(known)]
sure = (own.state == "placed") & (own.c_model >= 0.5)
far = set(own.image_id[sure & (own.apart > FAR)])
wrong = set(made.image_id[made.number.isin(WRONG_BASE)])
print(f"{made.image_id.nunique()} frames; left out {len(far)} far, {len(wrong)} wrong")
judged = pd.concat([people, own])[[*POINT, "state", "x", "y"]]
judged = judged[~judged.image_id.isin(far | wrong)]
if (judged.groupby("image_id").size() != len(SIX)).any():
    raise ValueError("a frame lacks a judged point")
before = pd.read_parquet(old / "train.parquet")
extra = images[images.image_id.isin(judged.image_id)]
if set(extra.image_id) & set(before.image_id):
    raise ValueError("a frame is in the training set already")
if set(extra.animal) & set(pd.read_parquet(old / "val.parquet").animal):
    raise ValueError("a rat is in training and validation")
frames = pd.concat([before, extra], ignore_index=True)
judged = pd.concat([pd.read_csv(root / "full-01/judged.csv"), judged])
judged = judged[judged.keypoint.isin(SIX) & judged.image_id.isin(frames.image_id)]
out.mkdir()
frames.to_parquet(out / "train.parquet")
to_labels(frames, judged, SIX).save(str(out / "train.slp"))
for file in ("val.slp", "val.parquet"):
    shutil.copy(old / file, out)
print(
    len(before), "frames before,", len(frames), "now,", frames.animal.nunique(), "rats"
)
new = judged[judged.image_id.isin(extra.image_id)]
print(
    "placed in the new ones",
    new[new.state == "placed"].keypoint.value_counts().to_dict(),
)
