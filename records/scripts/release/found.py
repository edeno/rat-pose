"""Percent of a recording's frames in which each point is sure (confidence 0.5 or more).

usage: found.py FOLDER ...   (of runs/tracks; from the repository)

The recordings are those of the last folder.
"""

import sys
from pathlib import Path

import pandas as pd

T, POINTS = Path("runs/tracks"), ["greenLED", "redLED_C", "tailBase"]
rows = []
for path in sorted((T / sys.argv[-1]).glob("*.parquet")):
    for run in sys.argv[1:]:
        t = pd.read_parquet(
            T / run / path.name, columns=["image_id", "keypoint", "confidence"]
        )
        sure = t.pivot(index="image_id", columns="keypoint", values="confidence") >= 0.5
        rows.append({"rec": path.stem[:22], "run": run, "frames": len(sure)})
        rows[-1] |= (100 * sure[POINTS].mean()).round(1).to_dict()
print(pd.DataFrame(rows).to_string(index=False))
