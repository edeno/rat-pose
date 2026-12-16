"""Jumps at equal coverage, speed and head direction, against the lab's stored tracks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "records/scripts/first_run")
from compare_lab import BODY, PER_PIXEL, lab_track, our_track

FOLDER = Path("runs/tracks") / (sys.argv[1] if len(sys.argv) > 1 else "first")
MODELS = [
    "RS4520250729_run",
    "RS4520250804_openfield",
    "IHKA_run_SA",
    "IHKA_run_SC142_SA",
]
GLOW = {"20250804_RS45_02_r1": [8500, 10075, 14047, 14575]}
for file in sorted(Path("runs/lab_tracks").glob("*.parquet")):
    video, model = file.stem.split("--")
    if model not in MODELS or not (FOLDER / f"{video}.parquet").exists():
        continue
    body, cm = BODY[video], PER_PIXEL[video]
    tracks = {"lab": lab_track(file), "shared": our_track(FOLDER / f"{video}.parquet")}
    index = tracks["lab"]["x"].index
    index = index[(index > 900) & (index < tracks["shared"]["x"].index.max() - 900)]
    print(f"== {video}")
    for k in ("tailBase", "hindJointL", "hindJointR"):
        line = []
        for share in (0.2, 0.4, 0.6, 0.8, 0.95):
            for who, t in tracks.items():
                c, x, y = (t[v][k].reindex(index) for v in ("confidence", "x", "y"))
                ok = c >= c.quantile(1 - share)
                x, y = x.where(ok), y.where(ok)
                jumps = (np.hypot(x.diff(), y.diff()) / body > 0.5).sum()
                line.append(f"{who} {jumps}")
            line.append("|")
        print(f"  {k}: jump frames at 20/40/60/80/95% of frames kept:", " ".join(line))
    heads = {}
    for who, t in tracks.items():
        cut = 0.95 if who == "lab" else 0.6
        ok = (t["confidence"][["greenLED", "redLED"]].reindex(index) >= cut).all(axis=1)
        x, y = (t[v][["greenLED", "redLED"]].reindex(index).where(ok) for v in "xy")
        mid = (
            pd.DataFrame(
                {"x": x.mean(axis=1, skipna=False), "y": y.mean(axis=1, skipna=False)}
            )
            * cm
        )
        smooth = mid.rolling(5, center=True).mean()
        speed = np.hypot(smooth.x.diff(2).shift(-1), smooth.y.diff(2).shift(-1)) * 15
        heads[who] = (
            mid,
            np.arctan2(y.greenLED - y.redLED, x.greenLED - x.redLED),
            speed,
        )
    (pa, ha, sa), (pb, hb, sb) = heads["lab"], heads["shared"]
    apart = np.hypot(pa.x - pb.x, pa.y - pb.y).dropna()
    turn = np.degrees((ha - hb + np.pi) % (2 * np.pi) - np.pi).abs().dropna()
    both = pd.concat([sa, sb], axis=1).dropna()
    fast = [(s > 4).to_numpy() for s in (both.iloc[:, 0], both.iloc[:, 1])]
    print(f"  compared {len(apart) / len(index):.1%} of frames")
    for name, e in (
        ("position cm", apart),
        ("head direction deg", turn),
        ("speed cm/s", (both.iloc[:, 0] - both.iloc[:, 1]).abs()),
    ):
        print(
            f"  {name}: median {e.median():.2f}, 95% {e.quantile(0.95):.2f}, 99.9% {e.quantile(0.999):.1f}, max {e.max():.0f}"
        )
    print(f"  moving faster than 4 cm/s: both agree {(fast[0] == fast[1]).mean():.2%}")
    for f in GLOW.get(video, []):
        p = [
            (
                who,
                *(round(float(t[v].greenLED[f]), 2) for v in ("x", "y", "confidence")),
            )
            for who, t in tracks.items()
        ]
        print("  hidden green LED", f, p)
