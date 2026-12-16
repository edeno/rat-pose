"""Line up the lab's stored tracks with our five-minute clips, using the LEDs.

Writes ``runs/lab_drafts/aligned/VIDEO--MODEL.parquet`` with our frame numbers, and
``offsets.csv``. Tracks that do not fit are left out.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DRAFTS = Path("runs/lab_drafts")
OUT = DRAFTS / "aligned"
LEDS = ["greenLED", "redLED"]
NAMES = {"redLED_C": "redLED", "hood base": "hoodBase", "hood_base": "hoodBase"}
OUT.mkdir(exist_ok=True)
rows = []
for file in sorted(DRAFTS.glob("*.parquet")):
    video = file.stem.split("--")[0]
    ours = Path("runs/mining") / f"{video}.parquet"
    if not ours.exists():
        continue
    t, lab = pd.read_parquet(ours), pd.read_parquet(file)
    lab["keypoint"] = lab.keypoint.replace(NAMES)
    best = None
    for led in LEDS:
        a = t[(t.keypoint == led)].set_index("image_id")
        b = (
            lab[lab.keypoint == led]
            .drop_duplicates("row")
            .set_index("row")
            .sort_index()
        )
        if b.empty:
            continue
        n, m = len(a), len(b)
        axy = a[["x", "y"]].where(a.confidence >= 0.8).to_numpy()
        bxy = b[["x", "y"]].where(b.confidence >= 0.9).to_numpy()
        use = np.flatnonzero(np.isfinite(axy[:, 0]))
        if len(use) < 500 or m < n:
            continue
        # spread over the clip, so that a still rat cannot hide a shift
        use = use[np.linspace(0, len(use) - 1, 400).astype(int)]
        offsets = np.arange(0, m - n + 1)
        miss = np.array(
            [
                np.nanmedian(np.hypot(*(bxy[use + o] - axy[use]).T))
                if np.isfinite(bxy[use + o, 0]).sum() > 100
                else np.inf
                for o in offsets
            ]
        )
        o = int(miss.argmin())
        away = np.abs(offsets - o) > 5
        second = miss[away].min() if away.any() else np.inf
        if best is None or miss[o] < best[1]:
            best = (o, miss[o], second, led)
    if best is None:
        rows.append((file.stem, None, None, None, None))
        continue
    o, miss, second, led = best
    rows.append((file.stem, o, round(miss, 1), round(second, 1), led))
    if miss <= 6:
        lab["image_id"] = lab.row - o
        n = t.image_id.nunique()
        lab[lab.image_id.between(0, n - 1)].drop(columns="row").to_parquet(
            OUT / file.name
        )
table = pd.DataFrame(rows, columns=["track", "offset", "px", "px_when_shifted", "led"])
table.to_csv(OUT / "offsets.csv", index=False)
print(table.to_string(index=False))
