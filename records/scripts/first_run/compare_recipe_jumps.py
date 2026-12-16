"""Jumps and agreement with the lab's tracks: usual against varied training images.

Same rat finder for both, whole videos, equal share of frames kept.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "records/scripts/first_run")
from compare_lab import BODY, lab_track, our_track

LAB = {
    "20250804_RS45_02_r1": "RS4520250804_openfield",
    "20251116_SC131_02_r1": "IHKA_run_SA",
}
RUNS = {"usual": "practice-p30", "varied": "practice_vary-p30", "first": "first"}
for video, model in LAB.items():
    body = BODY[video]
    lab = lab_track(Path(f"runs/lab_tracks/{video}--{model}.parquet"))
    tracks = {
        n: our_track(Path(f"runs/tracks/{f}/{video}.parquet")) for n, f in RUNS.items()
    }
    index = lab["x"].index
    index = index[(index > 900) & (index < tracks["usual"]["x"].index.max() - 900)]
    print(f"== {video}")
    for k in (
        "tailBase",
        "hindJointL",
        "hindJointR",
        "greenLED",
        "redLED",
        "tailMid",
        "tailTip",
    ):
        if k not in lab["x"]:
            continue
        for share in (0.8, 0.95):
            line = []
            for name, t in tracks.items():
                c, x, y = (t[v][k].reindex(index) for v in ("confidence", "x", "y"))
                ok = c >= c.quantile(1 - share)
                jumps = (
                    np.hypot(x.where(ok).diff(), y.where(ok).diff()) / body > 0.5
                ).sum()
                both = ok & (lab["confidence"][k].reindex(index) >= 0.95)
                d = (
                    np.hypot(
                        x - lab["x"][k].reindex(index), y - lab["y"][k].reindex(index)
                    )[both]
                    / body
                )
                line.append(
                    f"{name}: jumps {jumps:5d}, off lab >.25 {(d > 0.25).mean():6.2%} (n {both.sum()})"
                )
            print(f"  {k:10s} {share:.0%} kept  " + " | ".join(line))
