"""Count the frames where a sure point moves over half a body length in one step.

usage: leaps.py FOLDER ...   (of runs/tracks; from the repository)

The recordings are those of the last folder; every folder must have them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

T = Path("runs/tracks")
runs = sys.argv[1:]
K = ["greenLED", "redLED_C", "tailBase"]
# Rats whose tail base is too dark to measure: by the size of the ring of lights.
FAN = ["20220110_chip_04_r2", "20210403_pippin_04_r2", "20181219_fievel_04_r2"]
FAN += ["20170824_remy_04_r2"]
SPOKE = ["20240127_lewis_08_Rev2Session4", "20230806_julio_02_Seq2Session1"]
SPOKE += ["20231107_klein_10_Rev2Session5"]
FIXED = dict.fromkeys(FAN, 88) | dict.fromkeys(SPOKE, 98)
rows = []
for f in sorted((T / runs[-1]).glob("*.parquet")):
    length = FIXED.get(f.stem)
    for run in runs:
        t = pd.read_parquet(
            T / run / f.name, columns=["image_id", "keypoint", "x", "y", "confidence"]
        )
        t = t[t.keypoint.isin(K)]
        w = t.pivot(
            index="image_id", columns="keypoint", values=["x", "y", "confidence"]
        )
        assert (np.diff(w.index) == 1).all()
        x, y = w.x.where(w.confidence >= 0.5), w.y.where(w.confidence >= 0.5)
        if length is None:  # from the first run, so all runs share it
            m = np.hypot(
                x[K[:2]].mean(axis=1) - x.tailBase, y[K[:2]].mean(axis=1) - y.tailBase
            ).dropna()
            assert len(m) > 100
            length = m.quantile(0.9)
        step = np.hypot(x.diff(), y.diff()) / length
        rows.append(
            dict(
                rec=f.stem[:22],
                run=run.split("-with")[0],
                length=round(length),
                **(step > 0.5).sum(),
            )
        )
print(pd.DataFrame(rows).to_string(index=False))
