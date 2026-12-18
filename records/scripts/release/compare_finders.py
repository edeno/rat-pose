"""How much do the tracks of one pose model differ between two rat finders?

usage: compare_finders.py ROOT FOLDER_A FOLDER_B

For each recording that both folders of ROOT/runs/tracks hold: the share of frames in
which each has both LEDs, and how far apart the two put the LEDs where both have them.
No labels are used.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.tracks import SURE

root, a, b = Path(sys.argv[1]) / "runs/tracks", sys.argv[2], sys.argv[3]
LEDS = ["greenLED", "redLED_C"]


def leds(file: Path) -> pd.DataFrame:
    """One row per frame: x and y of both LEDs, blank where either is unsure."""
    t = pd.read_parquet(file, columns=["image_id", "keypoint", "x", "y", "confidence"])
    t = t[t.keypoint.isin(LEDS)].pivot(index="image_id", columns="keypoint")
    return t[["x", "y"]].where((t["confidence"] >= SURE).all(axis=1))


def between(w: pd.DataFrame) -> np.ndarray:
    """The point halfway between the LEDs, shape (n_frames, 2)."""
    return np.stack([w["x"].mean(axis=1), w["y"].mean(axis=1)], axis=1)


rows = []
for file in sorted((root / a).glob("*.parquet")):
    if not (root / b / file.name).exists():
        continue
    one, two = leds(file), leds(root / b / file.name)
    assert one.index.equals(two.index), file.name
    has_one, has_two = one.notna().all(axis=1), two.notna().all(axis=1)
    both = has_one & has_two
    apart = np.hypot(*(between(one) - between(two)).T)[both]
    gap = np.hypot(
        one["x", LEDS[0]] - one["x", LEDS[1]], one["y", LEDS[0]] - one["y", LEDS[1]]
    ).median()
    rows.append(
        {
            "video": file.stem,
            "frames": len(one),
            f"LEDs {a}": has_one.mean(),
            f"LEDs {b}": has_two.mean(),
            "only first": (has_one & ~has_two).mean(),
            "only second": (~has_one & has_two).mean(),
            "LED gap px": gap,
            "apart over 2 gaps": (apart > 2 * gap).mean(),
        }
    )
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(4).to_string(index=False))
