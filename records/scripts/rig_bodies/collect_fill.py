"""Collect added body points and hold them against people and a model.

usage: collect_fill.py BATCH...   (from the repository, PYTHONPATH=src)

Reads runs/rig_bodies/BATCH/a/out/*labels.json, and *again.json for the frames that
another labeller did once more, which take the place of the first. Writes
runs/rig_bodies/BATCH/labels.csv (image_id, keypoint, state, x, y, confidence, note,
animal, environment, body_length, and x_model, y_model, c_model, apart: the point of
``next`` behind ``next_finder`` and its distance in body lengths). Prints how many points
were placed, how far they are from people's labels of the same frames and from the
model's sure points, and where the hips lie, to see whether they were put by rule. The
model runs on CUDA_VISIBLE_DEVICES, once; its points are kept in BATCH/model.parquet.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.drafting import Crop, parse_draft
from rat_pose.predict import run_shared
from rat_pose.scene import scene_images
from rat_pose.train import saved_version

root, data = Path("runs/rig_bodies"), Path("data-next")
POINT = ["image_id", "keypoint"]
images, points, _ = read_dataset(data)
images = images.set_index("image_id", drop=False)
people = points[points.state == "placed"].set_index(POINT)[["x", "y"]]


def read_batch(batch: str) -> pd.DataFrame:
    """The labels of a batch in image pixels."""
    key = json.loads((root / batch / "key.json").read_text())
    frames, notes, asked = {}, {}, set()
    for ending in ("labels", "again"):
        for file in sorted((root / batch / "a/out").glob(f"*{ending}.json")):
            made = json.loads(file.read_text())
            if ending == "labels" and set(made["frames"]) & set(frames):
                raise ValueError(f"{file}: frames labelled twice")
            frames |= made["frames"]
            notes |= made.get("notes", {})
            asked |= {frozenset(points) for points in made["frames"].values()}
    if len(asked) != 1:
        raise ValueError(f"{batch}: frames differ in their points")
    crops = {n[1:]: Crop(k["x"], k["y"], k["side"], k["size"]) for n, k in key.items()}
    table = parse_draft(json.dumps({"frames": frames}), crops)
    about = pd.DataFrame(key).T.loc["a" + table.image_id].reset_index(drop=True)
    table = table.assign(note=table.image_id.map(notes), number=table.image_id)
    for column in ("image_id", "animal", "environment"):
        table[column] = about[column]
    return table.assign(body_length=about.body_length.astype(float))


def model_points(batch: str, ids: list[str]) -> pd.DataFrame:
    """The points of ``next`` in these frames."""
    file = root / batch / "model.parquet"
    if not file.exists():
        runs = Path("runs/shared")
        pose, finder = runs / "next/pose", runs / "next_finder/detector"
        frames = scene_images(images.loc[ids].reset_index(drop=True), data)
        config = pose / "train/pytorch_config.yaml"
        parts = saved_version(pose, 30), saved_version(finder, 10)
        run_shared(frames, config, *parts, "cuda:0").to_parquet(file)
    made = pd.read_parquet(file)
    return made.set_index(POINT)[["x", "y", "confidence"]]


def apart(table: pd.DataFrame, other: pd.DataFrame) -> pd.Series:
    """Distance to the same point of ``other`` in body lengths."""
    there = other.reindex(pd.MultiIndex.from_frame(table[POINT]))
    d = np.hypot(table.x.to_numpy() - there.x, table.y.to_numpy() - there.y)
    return d.to_numpy() / table.body_length.to_numpy()


tables = []
for batch in sys.argv[1:]:
    table = read_batch(batch)
    made = model_points(batch, table.image_id.unique().tolist())
    there = made.reindex(pd.MultiIndex.from_frame(table[POINT])).to_numpy()
    table[["x_model", "y_model", "c_model"]] = there
    table["apart"] = apart(table, made)
    table["people"] = apart(table, people)
    table.to_csv(root / batch / "labels.csv", index=False)
    tables.append(table.assign(batch=batch))
labels = pd.concat(tables, ignore_index=True)
placed = labels[labels.state == "placed"]
print(labels.groupby(["batch", "keypoint"]).state.value_counts().unstack())
near = placed.dropna(subset="people")
near = near.assign(ok=near.people <= 0.1, far=near.people > 0.3)
print("against people's labels of the same frames")
print(near.groupby("keypoint").agg(n=("ok", "size"), ok=("ok", "mean"),
      far=("far", "sum"), median=("people", "median")).round(3))  # fmt: skip
sure = placed[placed.c_model >= 0.5]
sure = sure.assign(ok=sure.apart <= 0.1, far=sure.apart > 0.3)
print("against the model where it is sure")
print(sure.groupby("keypoint").agg(n=("ok", "size"), ok=("ok", "mean"),
      far=("far", "sum"), median=("apart", "median")).round(3))  # fmt: skip
hidden = labels[(labels.state == "hidden") & (labels.c_model >= 0.8)]
print("called hidden where the model is at 0.8 or more")
print(hidden.groupby("keypoint").size().to_dict())
# where along the way from the lights to the tail base each labeller put the hips: a
# labeller that measured would show hardly any spread
lights = people[people.index.get_level_values(1).isin(["greenLED", "redLED_C"])]
lights = lights.groupby("image_id")[["x", "y"]].mean()
made = placed[placed.keypoint == "tailBase"].set_index("image_id")[["x", "y"]]
base = pd.concat([people.xs("tailBase", level=1), made])
base = base[~base.index.duplicated(keep="last")]
hips = placed[placed.keypoint.str.startswith("hind")]
start = lights.reindex(hips.image_id).to_numpy()
line = base.reindex(hips.image_id).to_numpy() - start
off = hips[["x", "y"]].to_numpy() - start
hips = hips.assign(along=(off * line).sum(1) / (line**2).sum(1))
hips["labeller"] = hips.batch + " " + (hips.number.astype(int) // 12).astype(str)
of_each = hips.groupby("labeller").along.agg(["size", "median", "std"])
print("hips along the line from the lights to the tail base")
print(hips.groupby("environment").along.describe(percentiles=[0.1, 0.9]).round(2))
print(of_each.sort_values("std").head(6).round(3))
