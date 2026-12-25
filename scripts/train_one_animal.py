"""Train an ordinary DeepLabCut model on a few frames of one animal.

A full-frame ResNet-50 that starts from ImageNet weights: the ordinary way to track one
animal, and a baseline for the shared model to beat. Training length, learning rate and
the meaning of blank labels are options, so that they can be chosen on a validation
animal.

    uv run scripts/train_one_animal.py mango --frames 10 --seed 0 --steps 10000
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from deeplabcut.pose_estimation_pytorch.apis.analyze_images import analyze_image_folder
from deeplabcut.pose_estimation_pytorch.apis.training import train
from deeplabcut.pose_estimation_pytorch.config import PoseConfig
from deeplabcut.pose_estimation_pytorch.data import COCOLoader
from deeplabcut.pose_estimation_pytorch.task import Task
from deeplabcut.pose_estimation_pytorch.utils import fix_seeds

from rat_pose.adaptation import choose_frames, load_adaptation_videos, test_frames
from rat_pose.build import read_dataset
from rat_pose.coco import body_lengths, to_coco
from rat_pose.keypoints import KEYPOINTS
from rat_pose.predict import to_table, use_one_thread
from rat_pose.train import lr_drops


def keep_keypoints(coco: dict, names: list[str], blanks: str) -> dict:
    """Keep only these keypoints.

    Blanks teach the model that the point is not there if ``blanks`` is "hidden", as in
    DeepLabCut projects, and teach it nothing if "ignored".
    """
    rows = [KEYPOINTS.index(name) for name in names]
    for annotation in coco["annotations"]:
        flat = np.reshape(annotation["keypoints"], (-1, 3))[rows]
        if blanks == "hidden":
            flat[flat[:, 2] < 0] = 0
        annotation["keypoints"] = flat.ravel().tolist()
    coco["categories"][0]["keypoints"] = names
    return coco


def build_config(
    names: list[str],
    folder: Path,
    *,
    epochs: int,
    seed: int,
    workers: int,
    rate: float,
) -> PoseConfig:
    """DeepLabCut's default single-animal ResNet-50, trained for ``epochs``.

    ``rate`` is the first learning rate; the later, lower ones scale with it.
    With no ``workers`` the GPU mostly waits for images to be augmented.
    """
    project = {
        "Task": "baseline",
        "scorer": "rat-pose",
        "date": "",
        "multianimalproject": False,
        "bodyparts": names,
        "project_path": str(folder),
    }
    path = folder / "train" / "pytorch_config.yaml"
    path.parent.mkdir(parents=True)
    config = PoseConfig.build(project, path, top_down=False, net_type="resnet_50")
    config["train_settings"]["epochs"] = epochs
    config["train_settings"]["seed"] = seed
    config["train_settings"]["dataloader_workers"] = workers
    if workers:  # restarting them every epoch is slow when an epoch is two batches
        config["train_settings"]["dataloader_kwargs"] = {"persistent_workers": True}
    optimizer = config["runner"]["optimizer"]["params"]
    scheduler = config["runner"]["scheduler"]["params"]
    scale = rate / optimizer["lr"]
    optimizer["lr"] = rate
    scheduler["lr_list"] = [[lr * scale for lr in lrs] for lrs in scheduler["lr_list"]]
    # keep the default learning rate steps at the same share of training
    scheduler["milestones"] = lr_drops(epochs)
    # use the final weights: picking a "best" one needs labels the model has not seen
    config["runner"]["eval_interval"] = epochs
    config["runner"]["snapshots"]["save_epochs"] = epochs
    config.to_yaml(path, overwrite=True)
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("animal")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--blanks", choices=["hidden", "ignored"], default="hidden")
    parser.add_argument("--rate", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs/one_animal"))
    args = parser.parse_args()

    images, points, _ = read_dataset(args.data)
    videos = load_adaptation_videos()[args.animal]
    chosen = choose_frames(images, videos, args.frames, seed=args.seed)
    train_images = images[images.image_id.isin(chosen)]
    labelled = set(points[points.image_id.isin(chosen)].keypoint)
    names = [name for name in KEYPOINTS if name in labelled]

    run = f"{args.animal}_n{args.frames}_s{args.seed}_{args.steps}_{args.blanks}"
    if args.rate != parser.get_default("rate"):
        run += f"_lr{args.rate:g}"
    folder = (args.runs / run).resolve()
    (folder / "annotations").mkdir(parents=True)
    (folder / "frames.txt").write_text("\n".join(chosen))
    coco = to_coco(train_images, points, body_lengths(images, points))
    coco = keep_keypoints(coco, names, args.blanks)
    for name in ("train.json", "test.json"):  # DeepLabCut requires both
        (folder / "annotations" / name).write_text(json.dumps(coco))

    batches = math.ceil(len(chosen) / 8)  # DeepLabCut's default batch size
    config = build_config(
        names,
        folder,
        epochs=math.ceil(args.steps / batches),
        seed=args.seed,
        workers=args.workers,
        rate=args.rate,
    )
    assert config["train_settings"]["batch_size"] == 8
    loader = COCOLoader(folder, folder / "train" / "pytorch_config.yaml")
    fix_seeds(args.seed)
    start = time.time()
    train(loader, loader.model_cfg, Task.BOTTOM_UP, device="cuda:0")
    minutes = (time.time() - start) / 60
    memory = torch.cuda.max_memory_allocated() / 1e9
    print(f"{run}: trained in {minutes:.1f} min, {memory:.1f} GB")

    snapshot = max(
        (folder / "train").glob("snapshot-*.pt"), key=lambda p: p.stat().st_mtime
    )
    held_out = test_frames(images, args.animal, videos)
    paths = dict(zip(held_out.path, held_out.image_id, strict=True))
    use_one_thread(loader.model_cfg)
    output = analyze_image_folder(
        model_cfg=loader.model_cfg,
        images=list(paths),
        snapshot_path=snapshot,
        device="cuda:0",
        max_individuals=1,
    )
    to_table(output, paths, names, run).to_parquet(folder / "predictions.parquet")
