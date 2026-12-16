"""Train one half of the shared two-step model: the rat finder or the pose model.

    uv run scripts/train_shared.py RUN_NAME --part pose --epochs 30

Both halves can be trained at once under the same name, on different GPUs.
"""

import argparse
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path

import cv2
import pandas as pd
import torch
from deeplabcut.pose_estimation_pytorch.apis.training import train
from deeplabcut.pose_estimation_pytorch.data import COCOLoader
from deeplabcut.pose_estimation_pytorch.modelzoo.utils import (
    get_super_animal_snapshot_path,
)
from deeplabcut.pose_estimation_pytorch.task import Task
from deeplabcut.pose_estimation_pytorch.utils import fix_seeds

from rat_pose.coco import BEYOND_BODY, body_lengths, to_coco
from rat_pose.splits import hold_out_practice_rigs, load_split_config
from rat_pose.train import (
    DETECTOR_NET,
    POSE_NET,
    SUPERANIMAL,
    balance,
    build_config,
    finder_images,
    hide_led_blanks,
    select_training,
    varied_transform,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--part", choices=["pose", "detector"], required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--images", type=int, help="use only this many, at random")
    parser.add_argument("--blank-leds", choices=["hidden", "ignored"], default="hidden")
    parser.add_argument("--tail-room", action="store_true", help="see to_coco")
    parser.add_argument(
        "--start",
        choices=["superanimal", "imagenet"],
        default="superanimal",
        help="pretrained weights that training starts from",
    )
    parser.add_argument("--vary", action="store_true", help="see varied_transform")
    parser.add_argument(
        "--practice", action="store_true", help="leave out the practice rigs"
    )
    parser.add_argument("--crop", type=int, default=256, help="pose input size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs/shared"))
    args = parser.parse_args()
    if args.vary and args.part == "detector":
        parser.error("--vary is only for the pose model")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    images = pd.read_parquet(args.data / "images.parquet")
    if args.practice:
        images = hold_out_practice_rigs(images, load_split_config())
    points = pd.read_parquet(args.data / "points.parquet")
    lengths = body_lengths(images, points)
    chosen = select_training(images)
    if args.blank_leds == "hidden":
        disputed = pd.read_csv(args.data / "conflicts.csv")
        points = hide_led_blanks(chosen, points, disputed)
    if args.part == "detector":
        # a tail label does not place the box when boxes ignore the tail
        seen = ~points.keypoint.isin(BEYOND_BODY) if args.tail_room else slice(None)
        chosen = finder_images(chosen, points[seen])
    if args.images:
        chosen = chosen.sample(args.images, random_state=args.seed)
    coco = to_coco(chosen, points, lengths, tail_room=args.tail_room)
    coco = balance(coco, dict(zip(chosen.path, chosen.animal, strict=True)))

    folder = (args.runs / args.run / args.part).resolve()
    (folder / "annotations").mkdir(parents=True)
    (folder / "annotations" / "train.json").write_text(json.dumps(coco))
    # DeepLabCut requires a test file; snapshots are scored separately
    few = {k: coco[k][:8] for k in ("images", "annotations")}
    (folder / "annotations" / "test.json").write_text(json.dumps({**coco, **few}))

    weights = None  # ImageNet
    if args.start == "superanimal":
        weights = {
            "pose": get_super_animal_snapshot_path(SUPERANIMAL, POSE_NET),
            "detector": get_super_animal_snapshot_path(SUPERANIMAL, DETECTOR_NET),
        }
    build_config(
        folder,
        args.epochs,
        args.seed,
        weights,
        batch=args.batch,
        workers=args.workers,
        crop=args.crop,
    )
    commit = ["git", "describe", "--always", "--dirty", "--abbrev=40"]
    tables = ("images.parquet", "points.parquet", "conflicts.csv")
    record = {
        **{k: str(v) for k, v in vars(args).items()},
        "commit": subprocess.check_output(
            commit, text=True, cwd=Path(__file__).parent
        ).strip(),
        "md5": {
            name: hashlib.md5((args.data / name).read_bytes()).hexdigest()
            for name in tables
        },
        "animals": sorted(chosen.animal.unique()),
        "entries": len(coco["images"]),
    }
    (folder / "run.json").write_text(json.dumps(record, indent=1))

    loader = COCOLoader(folder, folder / "train" / "pytorch_config.yaml")
    detector = args.part == "detector"
    config = loader.model_cfg["detector"] if detector else loader.model_cfg
    fix_seeds(args.seed)
    cv2.setNumThreads(1)  # loading workers otherwise compete for every core
    start = time.time()
    task = Task.DETECT if detector else Task.TOP_DOWN
    transform = varied_transform(config["data"]["train"]) if args.vary else None
    train(loader, config, task, device="cuda:0", transform=transform)
    minutes = (time.time() - start) / 60
    memory = torch.cuda.max_memory_allocated() / 1e9
    print(
        f"{args.run} {args.part}: {len(coco['images'])} entries, {args.epochs} epochs, "
        f"{minutes:.1f} min, {memory:.1f} GB"
    )
