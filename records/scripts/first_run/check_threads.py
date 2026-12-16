"""Were earlier predictions changed by DeepLabCut's two-thread inference?

Repeats run `first` (pose 12, finder 2) on the validation rats with one thread.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.predict import run_shared

run = Path("runs/shared/first")
images = pd.read_parquet("data/images.parquet")
images = images[images.split == "val"]
new = run_shared(
    images,
    run / "pose/train/pytorch_config.yaml",
    run / "pose/train/snapshot-012.pt",
    run / "detector/train/snapshot-detector-002.pt",
    "cuda:0",
)
old = pd.read_parquet(run / "val/pose012_finder002/predictions.parquet")
both = old.merge(new, on=["image_id", "keypoint"], suffixes=("", "_new"))
moved = np.hypot(both.x - both.x_new, both.y - both.y_new)
print(
    len(old),
    len(new),
    len(both),
    "missing in one only",
    (both.x.isna() != both.x_new.isna()).sum(),
)
print("largest move px", moved.max(), "moved over 0.5 px", (moved > 0.5).sum())
print("images with a moved point", both.image_id[moved > 0.5].nunique())
