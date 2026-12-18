"""Predict with the last pose model and finder 10 first, which is what compare.py reads.

usage: predict_last.py ROOT DATA RUN EPOCH FINDER_RUN

choose_snapshot.py scores every saved version, which takes over an hour; it uses the
predictions that are already there. Works with and without the empty scene.
"""

import sys
from pathlib import Path

import yaml

from rat_pose.build import read_dataset
from rat_pose.predict import run_shared
from rat_pose.splits import hold_out_practice_rigs, load_split_config
from rat_pose.train import uses_scene

root, data, run, epoch, finder_run = Path(sys.argv[1]), *sys.argv[2:]
runs = root / "runs/shared"
images, _, _ = read_dataset(root / data)
if finder_run.startswith("practice"):
    images = hold_out_practice_rigs(images, load_split_config())
images = images[images.split == "val"]
config = runs / run / "pose/train/pytorch_config.yaml"
if uses_scene(yaml.safe_load(config.read_text())):
    from rat_pose.scene import scene_images

    images = scene_images(images, root / data)


def saved(part: Path, number: int) -> Path:
    (file,) = (p for p in part.glob("*.pt") if p.stem.endswith(f"-{number:03d}"))
    return file


table = run_shared(
    images,
    config,
    saved(runs / run / "pose/train", int(epoch)),
    saved(runs / finder_run / "detector/train", 10),
    "cuda:0",
)
folder = runs / run / "val" / f"pose{int(epoch):03d}_finder010_{finder_run}"
folder.mkdir(parents=True, exist_ok=True)
part = folder / "predictions.part"
table.to_parquet(part)
part.rename(folder / "predictions.parquet")
