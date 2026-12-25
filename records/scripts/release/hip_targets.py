"""What does pose training tell the model about each point in one room's frames?

usage: hip_targets.py RUN ROOM [DRAWS]   (from the repository, PYTHONPATH=src)

Builds RUN's training entries as training does (its image changes, mirroring and scene
channel), draws DRAWS of ROOM's entries (default 300), and counts for each point the
flag that reaches the loss: 2 placed (taught where it is), 0 taught "not there", -1
ignored. Writes runs/hip_confidence/targets_RUN_ROOM.csv.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from deeplabcut.pose_estimation_pytorch import COCOLoader
from deeplabcut.pose_estimation_pytorch.data import dataset
from deeplabcut.pose_estimation_pytorch.task import Task

from rat_pose.build import read_dataset
from rat_pose.keypoints import KEYPOINTS
from rat_pose.scene import FORGET, SceneTransform, load_with_scene
from rat_pose.train import mirror_images, varied_transform

run, room = sys.argv[1], sys.argv[2]
draws = int(sys.argv[3]) if len(sys.argv) > 3 else 300
folder = Path("runs/shared") / run / "pose"
settings = json.loads((folder / "run.json").read_text())
loader = COCOLoader(folder, folder / "train" / "pytorch_config.yaml")
changes = loader.model_cfg["data"]["train"]
if settings["mirror"] == "True":
    changes = {**changes, "hflip": mirror_images()}
transform = varied_transform(changes)
if settings["scene"] == "True":
    dataset.load_image = load_with_scene
    transform = SceneTransform(transform, FORGET)
entries = loader.create_dataset(transform=transform, mode="train", task=Task.TOP_DOWN)

images = read_dataset(Path(settings["data"]))[0]
of_room = set(images.path[images.environment == room].map(lambda p: Path(p).name))
rows = [
    i
    for i, image in enumerate(entries.images)
    if Path(image["file_name"]).name in of_room
]
rng = np.random.default_rng(0)
flags = []
for i in rng.choice(rows, draws):
    item = entries[int(i)]
    flags.append(np.asarray(item["annotations"]["keypoints"])[0, :, 2])
flags = np.array(flags)
table = pd.DataFrame(
    {
        "placed": (flags > 0).mean(axis=0),
        "not_there": (flags == 0).mean(axis=0),
        "ignored": (flags < 0).mean(axis=0),
    },
    index=KEYPOINTS,
)
out = Path("runs/hip_confidence") / f"targets_{run}_{room}.csv"
table.to_csv(out)
print(f"{run}, {room}: {len(rows)} entries, {draws} draws")
print((table * 100).round(1).to_string())
