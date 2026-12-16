"""Run one of the lab's TensorFlow DeepLabCut models on a list of images.

Run this with an environment that has DeepLabCut with TensorFlow, not this repo's own:

    python scripts/predict_tf.py PROJECT images.csv predictions.csv

``images.csv`` needs the columns image_id and path. The project is only read. Output is
one row per image and keypoint, in original image pixels.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from deeplabcut.core.config import read_config_as_dict
from deeplabcut.pose_estimation_tensorflow.config import load_config
from deeplabcut.pose_estimation_tensorflow.core import predict
from PIL import Image


def latest_snapshot(project: Path) -> tuple[Path, Path]:
    """The test config and newest snapshot of the project's current iteration."""
    iteration = read_config_as_dict(project / "config.yaml")["iteration"]
    snapshots = (project / "dlc-models" / f"iteration-{iteration}").glob(
        "*/train/snapshot-*.index"
    )
    snapshot = max(snapshots, key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    return snapshot.parents[1] / "test" / "pose_cfg.yaml", snapshot.with_suffix("")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    config_path, snapshot = latest_snapshot(args.project)
    print("snapshot", snapshot)
    cfg = load_config(str(config_path))
    cfg["init_weights"] = str(snapshot)
    cfg["batch_size"] = 1
    session, inputs, outputs = predict.setup_pose_prediction(cfg, allow_growth=True)

    with open(args.images, newline="") as source, open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "source_keypoint", "x", "y", "confidence"])
        for row in csv.DictReader(source):
            image = np.asarray(Image.open(row["path"]).convert("RGB"))
            pose = predict.getpose(image, cfg, session, inputs, outputs)
            for name, (x, y, p) in zip(cfg["all_joints_names"], pose, strict=True):
                writer.writerow([row["image_id"], name, x, y, p])
