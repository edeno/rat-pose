"""Best box per frame against the path through five boxes: compare_paths.py VIDEO..."""

import sys
import time

import numpy as np
import pandas as pd

from rat_pose.boxes import choose_boxes

for video in sys.argv[1:]:
    table = pd.read_parquet(f"runs/boxes/{video}.parquet")
    n = pd.read_parquet(f"runs/tracks/all296/{video}.parquet").image_id.nunique()
    parts = dict(tuple(table.groupby("frame")))
    none = table.iloc[:0]
    parts = [parts.get(f, none) for f in range(n)]
    boxes = [p[["x", "y", "w", "h"]].to_numpy(float) for p in parts]
    scores = [p.score.to_numpy(float) for p in parts]
    start = time.time()
    path = choose_boxes(boxes, scores)
    took = time.time() - start
    best = np.array([0 if len(b) else -1 for b in boxes])
    size = np.median(table[["w", "h"]].max(axis=1)[table["rank"] == 0])

    def jumps(chosen, boxes=boxes, size=size):
        at = np.array(
            [
                b[c, :2] + b[c, 2:] / 2 if c >= 0 else (np.nan, np.nan)
                for b, c in zip(boxes, chosen, strict=True)
            ]
        )
        return int((np.hypot(*np.diff(at, axis=0).T) > size / 2).sum())

    changed = np.flatnonzero(path != best)
    groups = np.split(changed, np.flatnonzero(np.diff(changed) > 30) + 1)
    print(f"{video}: {n} frames, {took:.1f} s; jumps {jumps(best)} -> {jumps(path)};")
    print(f"  changed {len(changed)} frames in {len(groups)} moments,", end=" ")
    print(f"no box {np.mean(best < 0):.4f} -> {np.mean(path < 0):.4f}")
    np.save(f"runs/boxes/{video}.npy", path)
