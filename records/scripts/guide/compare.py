"""Compare changes to the training with the runs without them.

usage: compare.py ROOT WITHOUT,WITHOUT_SEED1 WITH,WITH_SEED1 [WITH,WITH_SEED1 ...]

Usable points at 5% wrong, pose 30 (or the last epoch given as RUN:EPOCH) with finder 10
of practice_room. Shown for all practice images, the validation rats and the left-out
rigs, and for each point. Runs that left out no rigs use the finder `room` and only have
the validation rats. The range comes from drawing whole videos again.
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.keypoints import KEYPOINTS
from rat_pose.report import common_points, match_rate_at_wrong, score_run
from rat_pose.splits import hold_out_practice_rigs, load_split_config

root = Path(sys.argv[1])
arms = [a.split(",") for a in sys.argv[2:]]
images, _, _ = read_dataset(root / "data-296")
held = hold_out_practice_rigs(images, load_split_config())
finder = "practice_room"
if not arms[0][0].startswith("practice"):
    held, finder = images, "room"
held = held[held.split == "val"]
rats = set(images.image_id[images.split == "val"])


def load(run: str) -> pd.DataFrame:
    name, _, epoch = run.partition(":")
    folder = f"pose{int(epoch or 30):03d}_finder010_{finder}"
    made = pd.read_parquet(
        root / "runs/shared" / name / "val" / folder / "predictions.parquet"
    )
    # the runs with traced tail points have names that the dataset does not know
    made = made[made.keypoint.isin([*KEYPOINTS, "redLED"])]
    with TemporaryDirectory() as copy:
        made.to_parquet(Path(copy) / "predictions.parquet")
        table = score_run(Path(copy), root / "data-296", held, hide_blanks=True)
    return common_points(table)


def rate(table: pd.DataFrame) -> float:
    return 100 * match_rate_at_wrong(table, 0.05).usable


scored = {run: load(run) for arm in arms for run in arm}
first = next(iter(scored.values()))
print({run: len(t) for run, t in scored.items()})
parts = {"all": lambda t: t.image_id.notna()}
parts["validation rats"] = lambda t: t.image_id.isin(rats)
parts["left-out rigs"] = lambda t: ~t.image_id.isin(rats)
if finder == "room":
    parts = {"all": parts["all"]}
wholes = list(parts)
for k in sorted(first.keypoint.unique()):
    parts[k] = lambda t, k=k: t.keypoint == k
rows = [
    {"part": part, "n": int(which(first).sum())}
    | {run: rate(t[which(t)]) for run, t in scored.items()}
    for part, which in parts.items()
]
print(pd.DataFrame(rows).round(1).to_string(index=False))

rng = np.random.default_rng(0)
for part in wholes:
    groups = {
        run: dict(list(t[parts[part](t)].groupby("video"))) for run, t in scored.items()
    }
    videos = np.array(sorted(next(iter(groups.values()))))
    draws = [videos] + [rng.choice(videos, len(videos)) for _ in range(200)]
    rates = {
        run: np.array([rate(pd.concat([g[v] for v in d if v in g])) for d in draws])
        for run, g in groups.items()
    }
    base = np.mean([rates[r] for r in arms[0]], axis=0)
    for arm in arms[1:]:
        gain = np.mean([rates[r] for r in arm], axis=0) - base
        low, high = np.percentile(gain[1:], [2.5, 97.5])
        print(f"{part}: {arm[0]} {gain[0]:+.1f} points, 95% {low:.1f} to {high:.1f}")
