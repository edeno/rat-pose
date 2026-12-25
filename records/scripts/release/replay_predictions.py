"""A pose model's answer for every training frame of its own run, for --replay.

usage: replay_predictions.py POSE_RUN[:EPOCH] [FRAMES]   (PYTHONPATH=src)

Each training entry of POSE_RUN (runs/shared/POSE_RUN/pose/annotations/train.json) is
predicted once with that run's pose model at EPOCH (default 6), inside the entry's own
training box, so the points are found in the picture the model is trained on. FRAMES
limits it to the first so many, for a trial. Writes runs/replay/POSE_RUN-EPOCH.parquet
for `train_shared.py --replay`.
"""

import json
import sys
from pathlib import Path

import numpy as np

from rat_pose.build import read_dataset
from rat_pose.predict import model_points, open_runners, to_table, uses_scene
from rat_pose.scene import scene_images, show_scene
from rat_pose.train import saved_version

run, _, epoch = sys.argv[1].partition(":")
epoch = int(epoch or 6)
frames = int(sys.argv[2]) if len(sys.argv) > 2 else None
folder = Path("runs/shared") / run
entries = json.loads((folder / "pose/annotations/train.json").read_text())
settings = json.loads((folder / "pose/run.json").read_text())
data = Path(settings["data"])
images = read_dataset(data)[0]
images = images[images.split != "excluded"]  # never trained on, and without a scene
if settings["scene"] == "True":
    images = scene_images(images, data)
ids = dict(zip(images.path.astype(str), images.image_id, strict=True))

files = {image["id"]: image["file_name"] for image in entries["images"]}
boxes = {}  # an image that training repeats is predicted once
for entry in entries["annotations"]:
    box = {"bboxes": np.array([entry["bbox"]]), "bbox_scores": np.array([1.0])}
    boxes.setdefault(files[entry["image_id"]], box)
todo = list(boxes.items())[:frames]

pose_runner, _, model = open_runners(
    folder / "pose/train/pytorch_config.yaml",
    saved_version(folder / "pose", epoch),
    saved_version(folder / "detector", 10),
    "cuda:0",
    batch_size=8,
    boxes=1,
)
if uses_scene(model):
    show_scene(pose_runner)
found = pose_runner.inference(todo)
output = {file: {**box, **made} for (file, box), made in zip(todo, found, strict=True)}
paths = {file: ids[file] for file, _ in todo}
table = to_table(output, paths, model_points(model), f"{run}-{epoch}")
out = Path("runs/replay")
out.mkdir(parents=True, exist_ok=True)
table.to_parquet(out / f"{run}-{epoch}.parquet")
sure = table[table.confidence >= 0.6].groupby("keypoint").size() / len(todo)
print(f"{len(todo)} frames; share at 0.6 or more:")
print(sure.round(2).to_string())
