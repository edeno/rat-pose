"""Run a shared model on the frames in data/added, to draft or judge their points.

    CUDA_VISIBLE_DEVICES=N uv run records/scripts/hard_500/draft_added.py RUN POSE FINDER_RUN FINDER

Writes ``runs/checking/models/RUN.parquet`` in pixels of the whole frame.
"""

import sys
from pathlib import Path

import pandas as pd

from rat_pose.predict import run_shared
from rat_pose.sources import read_image

if __name__ == "__main__":
    run, pose, finder_run, finder = sys.argv[1:]
    shared = Path("runs/shared")
    (pose_file,) = (shared / run / "pose/train").glob(f"*-{int(pose):03}.pt")
    (finder_file,) = (shared / finder_run / "detector/train").glob(
        f"*-{int(finder):03}.pt"
    )
    images = pd.DataFrame(
        [read_image(p) for p in sorted(Path("data/added").glob("*.png"))]
    )
    config = shared / run / "pose/train/pytorch_config.yaml"
    table = run_shared(images, config, pose_file, finder_file, "cuda:0")
    out = Path("runs/checking/models")
    out.mkdir(exist_ok=True)
    table.to_parquet(out / f"{run}.parquet")
    print(len(images), "frames")
