"""Mean score of every adapted model, beside the shared model on the same frames."""

import re
from pathlib import Path

import pandas as pd

rows = []
for file in sorted(Path("runs/adapted").glob("*/scores.csv")):
    name = re.match(
        r"(?P<base>\w+?)_(?P<rat>[a-z]+\d*)_n(?P<n>\d+)_s(?P<seed>\d)(?:_(?P<steps>\d+)_(?P<rate>[^_]+)_(?P<share>[^_]+))?$",
        file.parent.name,
    )
    t = pd.read_csv(file)
    parts = {
        g: t[t.keypoint.isin(k)]
        for g, k in {
            "LEDs": ["greenLED", "redLED"],
            "hips": ["hindJointL", "hindJointR"],
            "tail base": ["tailBase"],
            "tail": ["tailMid", "tailTip"],
        }.items()
    }
    rows.append(
        {
            **name.groupdict(),
            "all": t.usable_5.mean(),
            "all_1": t.usable.mean(),
            **{g: p.usable_5.mean() for g, p in parts.items()},
        }
    )
t = pd.DataFrame(rows).astype({"n": int})
print(
    t.sort_values(["rat", "n", "steps", "rate", "share", "seed"])
    .round(3)
    .to_string(index=False)
)
