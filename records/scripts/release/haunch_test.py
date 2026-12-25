"""Pose runs against the labels kept for scoring the settled hip (the haunch).

usage: haunch_test.py NAME FINDER_RUN[:EPOCH]|whole POSE_RUN[:EPOCH] ...
       (from the repository, PYTHONPATH=src)

NAME is a folder of runs/rig_bodies made by rig_bodies/haunch_labels.py: its
held_frames.csv are predicted with each pose run (epoch 30 unless given) behind the
finder (epoch 10 unless given), or without one if the runs are whole-image models
(whole), and scored against held_labels.csv (the points two
labellers agreed on) and, for the lights and the tail base, people's labels.

Prints and writes runs/haunch_test/NAME/scores.csv, by run, group of frames and group
of points: the labels, how many the model has within a tenth of a body length (right),
at confidence 0.5 or more (sure) and both (usable), the median distance in body
lengths, and for the hips the median place along the line from the lights to the tail
base of the model's point and of the label. A group of frames is a rig; the rigs that
people labelled with the hip at the flank are marked "people's".
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.predict import run_shared, run_whole
from rat_pose.scene import scene_images
from rat_pose.train import saved_version

GROUPS = {
    "hips": ["hindJointL", "hindJointR"],
    "spine1": ["spine1"],
    "tailMid": ["tailMid"],
    "tailTip": ["tailTip"],
    "lights": ["greenLED", "redLED_C"],
    "tailBase": ["tailBase"],
}
PEOPLES = ["lights", "tailBase"]  # scored against people's labels where they exist
PEOPLE_RIGS = ["haunch-held-01"]  # batches in rigs that people labelled in full
NEAR, SURE = 0.1, 0.5

name, finder_run, pose_runs = sys.argv[1], sys.argv[2], sys.argv[3:]
finder_run, _, epoch = finder_run.partition(":")
epoch = int(epoch or 10)
data, shared = Path("data-final"), Path("runs/shared")
folder = Path("runs/rig_bodies") / name
out = Path("runs/haunch_test") / name
images, points, _ = read_dataset(data)
frames = images[images.image_id.isin(pd.read_csv(folder / "held_frames.csv").image_id)]
labels = pd.read_csv(folder / "held_labels.csv")
length = labels.groupby("image_id").body_length.first()
batch = labels.groupby("image_id").batch.first()
group = frames.set_index("image_id").environment.loc[batch.index]
group = group.where(~batch.isin(PEOPLE_RIGS), "people's " + group)
people = points[(points.state == "placed") & points.image_id.isin(batch.index)]
names = sum((GROUPS[g] for g in PEOPLES), [])
people = people[people.keypoint.isin(names)]
ours = labels[
    ~labels.set_index(["image_id", "keypoint"]).index.isin(
        people.set_index(["image_id", "keypoint"]).index
    )
]
truth = pd.concat([people, ours])[["image_id", "keypoint", "x", "y"]]

spot = truth.pivot_table(index="image_id", columns="keypoint", values=["x", "y"])
led = np.nanmean(
    [spot.xs(k, axis=1, level=1).to_numpy() for k in GROUPS["lights"]], axis=0
)
led = pd.DataFrame(led, index=spot.index, columns=["x", "y"])
base = spot.xs("tailBase", axis=1, level=1)


def along(table):
    """Place of each row's x, y from the lights (0) to the tail base (1)."""
    start = led.loc[table.image_id].to_numpy()
    axis = base.reindex(table.image_id).to_numpy() - start
    d = table[["x", "y"]].to_numpy() - start
    return (d * axis).sum(1) / (axis**2).sum(1)


rows = []
for pose_run in pose_runs:
    pose_run, _, pose_epoch = pose_run.partition(":")
    pose_epoch = int(pose_epoch or 30)
    tag = pose_run + (f"-{pose_epoch}" if pose_epoch != 30 else "")
    tag += f"+{finder_run}" + (f"-{epoch}" if epoch != 10 else "")
    made_at = out / tag / "predictions.parquet"
    if not made_at.exists():
        made_at.parent.mkdir(parents=True, exist_ok=True)
        part = shared / pose_run / ("whole" if finder_run == "whole" else "pose")
        config = part / "train/pytorch_config.yaml"
        pose = saved_version(part, pose_epoch)
        if finder_run == "whole":
            made = run_whole(frames, config, pose, "cuda:0")
        else:
            finder = saved_version(shared / finder_run / "detector", epoch)
            with_scene = scene_images(frames, data)
            made = run_shared(with_scene, config, pose, finder, "cuda:0")
        made.to_parquet(made_at)
    made = pd.read_parquet(made_at)
    both = truth.merge(made, on=["image_id", "keypoint"], suffixes=("", "_model"))
    if len(both) != len(truth):
        raise ValueError(f"{tag}: {len(truth) - len(both)} labels have no prediction")
    apart = np.hypot(both.x - both.x_model, both.y - both.y_model)
    both["apart"] = apart / both.image_id.map(length)
    both["right"] = both.apart <= NEAR
    both["sure"] = both.confidence >= SURE
    both["usable"] = both.right & both.sure
    both["frames"] = both.image_id.map(group)
    both["label_along"] = along(both)
    model = both[["image_id"]].assign(x=both.x_model, y=both.y_model)
    both["model_along"] = along(model)
    for points_name, members in GROUPS.items():
        part = both[both.keypoint.isin(members)]
        for frames_name, of in part.groupby("frames"):
            hips = points_name == "hips"
            rows.append(
                {
                    "run": tag,
                    "frames": frames_name,
                    "points": points_name,
                    "labels": len(of),
                    "right": of.right.mean() * 100,
                    "sure": of.sure.mean() * 100,
                    "usable": of.usable.mean() * 100,
                    "median_apart": of.apart.median(),
                    "model_along": of.model_along.median() if hips else np.nan,
                    "label_along": of.label_along.median() if hips else np.nan,
                }
            )
table = pd.DataFrame(rows)
path = out / "scores.csv"
if path.exists():
    old = pd.read_csv(path)
    table = pd.concat([old[~old.run.isin(table.run)], table])
table.to_csv(path, index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
print(table.round(2).to_string(index=False))
