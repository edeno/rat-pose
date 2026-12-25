"""Pick frames to label from a recording in a rig the model has not seen.

usage: pick_new_rig.py TRACKS.parquet RECORDING ANIMAL ENVIRONMENT NAME [SCORE]
       (from the repository, PYTHONPATH=src)

Writes runs/rig_bodies/NAME-train.csv, 22 random frames and 18 in which the tracked
lights look wrong, and runs/rig_bodies/NAME-score.csv, 24 random frames that are never
to be trained; for make_batch.py's pictures option. The lights look wrong where only
one is found, where the two are closer or further apart than in 98% of frames, or where
the line between them turns by more than 45 degrees from one frame to the next. No two
frames are within five seconds of each other. A frame in which no light is found counts
as one where they look wrong if a light is found within five seconds before and after,
and the crop goes where the light would be between the two; other frames without a light
are left out, as the rat is mostly not there. With SCORE, only that many random frames
for scoring are picked, for a rat that is to stay unseen in a rig the model knows.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM, WRONG, SCORE, SEED = 22, 18, 24, 2
APART, TURN = 150, 45  # frames, degrees
tracks, recording, animal, environment, name = sys.argv[1:6]
only = int(sys.argv[6]) if len(sys.argv) > 6 else 0
t = pd.read_parquet(tracks, columns=["image_id", "keypoint", "x", "y", "confidence"])
t = t[t.keypoint.isin(["greenLED", "redLED_C"])]
wide = t.pivot(index="image_id", columns="keypoint", values=["x", "y", "confidence"])
sure = wide["confidence"] >= 0.5
x, y = wide["x"].where(sure), wide["y"].where(sure)
dx, dy = x.greenLED - x.redLED_C, y.greenLED - y.redLED_C
gap, way = np.hypot(dx, dy), np.degrees(np.arctan2(dy, dx))
turn = ((way.diff() + 180) % 360 - 180).abs()
odd = (sure.sum(axis=1) == 1) | (gap < gap.quantile(0.01)) | (gap > gap.quantile(0.99))
odd |= turn > TURN
spot = pd.DataFrame({"x": x.median(axis=1), "y": y.median(axis=1)})
found = sure.any(axis=1)
bridge = pd.Series(found.index.where(found), index=found.index, dtype=float)
gap_before, gap_after = found.index - bridge.ffill(), bridge.bfill() - found.index
seen = found | ((gap_before <= APART) & (gap_after <= APART))
odd |= ~found
spot = spot.interpolate(limit_area="inside")
rng = np.random.default_rng(SEED)
taken: list[int] = []


def take(allowed: pd.Series, n: int) -> list[int]:
    """n random frames among the allowed ones, far from every frame taken so far."""
    chosen = []
    for frame in rng.permutation(allowed.index[allowed]):
        if all(abs(frame - other) >= APART for other in taken):
            chosen.append(int(frame))
            taken.append(int(frame))
        if len(chosen) == n:
            return chosen
    raise ValueError(f"only {len(chosen)} of {n} frames")


sets = {"score": take(seen, only or SCORE)}
if not only:
    sets["train"] = take(seen & odd, WRONG) + take(seen, RANDOM)
print(f"lights look wrong in {(odd & seen).sum() / seen.sum():.1%} of frames")
for part, frames in sets.items():
    table = pd.DataFrame({"frame": sorted(frames)})
    table["file"], table["recording"] = recording, Path(recording).stem
    table["animal"], table["environment"] = animal, environment
    table[["x", "y"]] = spot.loc[table.frame].to_numpy()
    table["looks_wrong"] = odd.loc[table.frame].to_numpy()
    table.to_csv(Path("runs/rig_bodies") / f"{name}-{part}.csv", index=False)
    dark = (~found.loc[table.frame]).sum()
    print(
        part,
        len(table),
        "frames,",
        table.looks_wrong.sum(),
        "look wrong,",
        dark,
        "dark",
    )
