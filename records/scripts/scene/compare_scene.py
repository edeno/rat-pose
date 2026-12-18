"""Compare models with and without the empty scene on validation rats, two seeds each."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.report import common_points, match_rate_at_wrong, score_run

root = Path(sys.argv[1])
arms = {
    "without": ("all296", "all296_seed1"),
    "with": ("scene296", "scene296_seed1"),
}
images, _, _ = read_dataset(root / "data-296")
images = images[images.split == "val"]
scored = {}
for arm, runs in arms.items():
    for run in runs:
        folder = root / "runs/shared" / run / "val/pose030_finder010_room"
        scored[arm, run] = common_points(
            score_run(folder, root / "data-296", images, hide_blanks=True)
        )


def rate(table: pd.DataFrame) -> float:
    return 100 * match_rate_at_wrong(table, 0.05).usable


def gain(tables: dict) -> float:
    means = {arm: np.mean([rate(tables[arm, r]) for r in arms[arm]]) for arm in arms}
    return means["with"] - means["without"]


rows = []
for by in ("keypoint", "animal"):
    for value in sorted(next(iter(scored.values()))[by].unique()):
        part = {key: table[table[by] == value] for key, table in scored.items()}
        rates = {run: rate(table) for (_, run), table in part.items()}
        rows.append({by: value, "n": len(next(iter(part.values()))), **rates})
print(pd.DataFrame(rows).round(1).to_string(index=False))

rng = np.random.default_rng(0)
videos = next(iter(scored.values())).video.unique()
groups = {key: dict(list(table.groupby("video"))) for key, table in scored.items()}
draws = []
for _ in range(300):
    chosen = rng.choice(videos, len(videos))
    draws.append(
        gain({key: pd.concat([g[v] for v in chosen]) for key, g in groups.items()})
    )
low, high = np.percentile(draws, [2.5, 97.5])
print(f"gain {gain(scored):.1f} points, 95% {low:.1f} to {high:.1f}")
