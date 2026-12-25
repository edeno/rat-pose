"""Where a model puts every point of the training frames, next to its label.

usage: judge_labels.py ROOT RUN EPOCH FOLDER

See judge_all.sh for the models. Those after 6 of 30 epochs have seen the labels, but
still miss the odd ones. Those of the practice runs never saw the rigs that they leave
out. Boxes come from the labels.
"""

import sys
from pathlib import Path

import numpy as np
from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
from deeplabcut.pose_estimation_pytorch.config import PoseConfig

from rat_pose.build import read_dataset
from rat_pose.coco import body_lengths, estimate_body_length, to_coco
from rat_pose.predict import model_points, to_table, use_one_thread
from rat_pose.splits import hold_out_practice_rigs, load_split_config
from rat_pose.train import saved_version
from rat_pose.training_data import select_training

root, run, epoch = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
images, points, _ = read_dataset(root / "data-next")
practice = hold_out_practice_rigs(images, load_split_config())
left_out = set(practice.image_id[practice.split != "train"])
images = select_training(images)
lengths = body_lengths(images, points)
coco = to_coco(images, points, lengths, tail_room=True)
names = {i["id"]: i["file_name"] for i in coco["images"]}
boxes = {names[a["image_id"]]: a["bbox"] for a in coco["annotations"]}
images = images[images.path.isin(boxes)]
size = zip(images.width, images.height, strict=True)
where = zip(images.animal, images.environment, size, strict=True)
images = images.assign(length=[estimate_body_length(lengths, *w) for w in where])

part = root / "runs/shared" / run / "pose"
config = PoseConfig.from_any(part / "train/pytorch_config.yaml")
config["detector"] = None
use_one_thread(config)
if run.startswith("practice"):
    images = images[images.image_id.isin(left_out)]
runner = get_pose_inference_runner(
    model_config=config,
    snapshot_path=saved_version(part, epoch),
    device="cuda:0",
    max_individuals=1,
    batch_size=32,
)
one = np.ones(1)
given = [
    (p, {"bboxes": np.array([boxes[p]], float), "bbox_scores": one})
    for p in images.path
]
found = dict(zip(images.path, runner.inference(given), strict=True))
ids = dict(zip(images.path, images.image_id, strict=True))
table = to_table(found, ids, model_points(config), run)
table = table[["image_id", "keypoint", "x", "y", "confidence", "model_id"]]
table = table.merge(images[["image_id", "length"]], on="image_id")
label = points[["image_id", "keypoint", "x", "y", "state"]]
table = table.merge(
    label, on=["image_id", "keypoint"], how="left", suffixes=("", "_label")
)
table["error"] = np.hypot(table.x - table.x_label, table.y - table.y_label)
table["error"] /= table.length
table.to_parquet(Path(sys.argv[4]) / f"{run}.parquet")
