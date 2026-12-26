"""Score whole-image models on the final test as plain DeepLabCut runs them.

usage: plain_runs.py REPEATS RUN...   (from the repository, PYTHONPATH=src)

As plain_score.py, for any runs and without our border. Each run is scored once with the
padding fixed at the top left in its settings, and REPEATS times untouched: DeepLabCut
then pads every picture at a random place, so the same weights score differently each
time. A point is right within a tenth of a body length at a confidence of 0.5 or more.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

code = Path("records/scripts/release/plain_score.py").read_text()
known = {"__name__": "plain_score"}
exec(code.split("for run in (")[0], known)  # its labels and models, not its run
labels = known["labels"]
part = labels.keypoint.map(
    dict.fromkeys(known["LIGHTS"], "lights")
    | dict.fromkeys(known["HIPS"], "hips")
    | {"tailBase": "tail base", "tailTip": "tail tip"}
)
part[part == "hips"] = part[part == "tail base"] = "hips + tail base"


def score(run: str, *, fixed: bool) -> pd.Series:
    """Whether each labelled point is right."""
    made = known["whole"](run, margin=False, place=fixed)
    both = labels.merge(
        made[["image_id", "keypoint", "x", "y", "confidence"]],
        on=["image_id", "keypoint"],
        how="left",
        suffixes=("", "_m"),
        validate="one_to_one",
    )
    near = np.hypot(both.x - both.x_m, both.y - both.y_m) / both.body_length
    return (near <= 0.1) & (both.confidence >= 0.5)


repeats, by_rat, lights = int(sys.argv[1]), {}, {}
body = part == "hips + tail base"
print("of", part.value_counts().to_dict())
for run in sys.argv[2:]:
    fixed = score(run, fixed=True)
    by_rat[run] = fixed[body].groupby(labels.recording[body]).sum()
    lights[run] = fixed[part == "lights"].groupby(labels.recording).sum()
    print(run, "fixed", fixed.groupby(part).sum().to_dict(), flush=True)
    if repeats:
        free = pd.DataFrame(
            [score(run, fixed=False).groupby(part).sum() for _ in range(repeats)]
        )
        print(free.agg(["mean", "std", "min", "max"]).round(1).to_string(), flush=True)
of = labels.recording[body].value_counts()
print("hips and tail base by recording, padding fixed")
print(pd.DataFrame(by_rat).assign(of=of).to_string())
of = labels.recording[part == "lights"].value_counts()
print("lights by recording, padding fixed")
print(pd.DataFrame(lights).assign(of=of).to_string())
