"""Do raw tracks on whole videos obey a rat's mechanics? Limits come from hand labels."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path("runs/tracks") / (sys.argv[1] if len(sys.argv) > 1 else "first")
SURE = 0.5
JUMP = 0.5  # LED-to-tail-base lengths in one frame, about 2 m/s at 30 frames/s
POINTS = (
    "greenLED redLED earL earR hoodBase spine1 spine2 hindJointL hindJointR".split()
)
POINTS += ["tailBase", "tailMid"]
labels = pd.read_parquet("data/points.parquet")
labels = labels[labels.state == "placed"]
images = pd.read_parquet("data/images.parquet").set_index("image_id")


def wide(table, value, index="image_id"):
    return table.pivot(index=index, columns="keypoint", values=value)


def gap(x, y, a, b):
    return np.hypot(x[a] - x[b], y[a] - y[b])


events = []
for file in sorted(FOLDER.glob("*_r1.parquet")):
    animal, size = file.stem.split("_")[1].lower(), None
    t = pd.read_parquet(file)
    t["keypoint"] = t.keypoint.replace("redLED_C", "redLED")  # the later name
    x, y, c = (wide(t, v) for v in ("x", "y", "confidence"))
    x, y = x.where(c >= SURE), y.where(c >= SURE)
    mine = images[
        (images.animal == animal) & images.video.str.lower().str.contains(file.stem[:8])
    ]
    mine = mine.index[mine.video.str.lower().str.endswith(("_2", "_4", "_6", "_8"))]
    known = labels[labels.image_id.isin(mine)]
    lx, ly = wide(known, "x"), wide(known, "y")
    n = len(x)
    led_gap, body = gap(lx, ly, "greenLED", "redLED"), None
    long = pd.concat(
        [gap(lx, ly, k, "tailBase") for k in ("greenLED", "redLED")], axis=1
    ).max(axis=1)
    body = long.median()
    print(f"== {file.stem}: {n} frames, {len(lx)} labelled, body {body:.0f} px")
    print("  share sure:", {k: round(float(x[k].notna().mean()), 2) for k in POINTS})

    def note(name, bad):
        bad = np.flatnonzero(np.asarray(bad.fillna(False), bool))
        runs = np.split(bad, np.flatnonzero(np.diff(bad) > 15) + 1) if len(bad) else []
        print(
            f"  {name}: {len(bad)} frames, {len(runs)} moments, {len(bad) / n * 1e4:.1f} per 10,000 frames"
        )
        events.extend((file.stem, name, r[0], r[-1], len(r)) for r in runs)

    limit = led_gap.max() * 1.15
    note(f"LEDs over {limit:.0f} px apart", gap(x, y, "greenLED", "redLED") > limit)
    limit = long.max() * 1.15
    note(
        f"head to tail base over {limit:.0f} px",
        gap(x, y, "redLED", "tailBase") > limit,
    )
    for k in POINTS:
        step = np.hypot(x[k].diff(), y[k].diff()) / body
        back = np.hypot(x[k].diff(2), y[k].diff(2)) / body
        note(f"{k} jumps", step > JUMP)
    fx = x[["greenLED", "redLED"]].mean(axis=1) - x.tailBase
    fy = y[["greenLED", "redLED"]].mean(axis=1) - y.tailBase
    for a, b in (("hindJointL", "hindJointR"), ("earL", "earR")):
        dx, dy = x[b] - x[a], y[b] - y[a]
        side = (fx * dy - fy * dx) / np.hypot(fx, fy) / np.hypot(dx, dy)
        near = side.rolling(15, center=True, min_periods=5).median()
        note(f"{a[:-1]} sides flip briefly", (side < -0.5) & (near > 0.5))
pd.DataFrame(events, columns=["video", "check", "first", "last", "frames"]).to_csv(
    FOLDER / "events.csv", index=False
)
