"""Run two saved versions of the first shared model on the bursts."""
from pathlib import Path

import pandas as pd

from rat_pose.predict import run_shared

OUT, RUN = Path("runs/candidates"), Path("runs/shared/first")
frames = pd.read_parquet(OUT / "frames.parquet")
finder = next((RUN / "detector/train").glob("*-002.pt"))
for epoch in (24, 12):
    pose = next((RUN / "pose/train").glob(f"*-{epoch:03}.pt"))
    table = run_shared(frames, RUN / "pose/train/pytorch_config.yaml", pose, finder, "cuda:0")
    table.to_parquet(OUT / f"predictions_{epoch}.parquet")
    print(epoch, len(table), flush=True)
