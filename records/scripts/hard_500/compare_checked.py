"""Compare a checked batch with its drafts: Claude's final drafts and the models' own.

usage: compare_checked.py NAME MODEL_KEY.json

MODEL_KEY is the key as it was before Claude's changes, with the crops and sources of the
models' drafts. Distances are in body lengths.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.drafting import Crop

name, model_key = sys.argv[1], Path(sys.argv[2])
folder = Path("runs/checking")
read = lambda kind: json.loads((folder / f"{name}-{kind}.json").read_text())
checked, draft, models = (read(k)["frames"] for k in ("checked", "draft", "models"))
key, old_key = read("key"), json.loads(model_key.read_text())
moments = pd.read_csv("runs/mining/moments.csv").set_index(["video", "frame"])


def place(labels, k, point):
    """Position in the whole image, "hidden", or None without a label."""
    label = labels.get(point)
    if label is None or label["state"] == "hidden":
        return label and "hidden"
    crop = Crop(k["x"], k["y"], k["side"], k["size"])
    return crop.to_image(np.array([[label["x"], label["y"]]]))[0]


def judge(drafted, final, body):
    if isinstance(drafted, np.ndarray) and isinstance(final, np.ndarray):
        return np.linalg.norm(drafted - final) / body
    kind = lambda p: "placed" if isinstance(p, np.ndarray) else (p or "none")
    return f"{kind(drafted)} to {kind(final)}"


rows = []
for frame, labels in checked.items():
    k, old = key[frame], old_key[frame]
    body = moments.loc[(k["video"], k["frame"]), "body"]
    body = float(np.ravel(body)[0])
    for point in sorted({*labels, *draft[frame], *models[frame]}):
        final = place(labels, k, point)
        rows.append(
            {
                "frame": frame,
                "point": point,
                "source": k["from"].get(point, "none"),
                "model": old["from"].get(point, "none"),
                "from draft": judge(place(draft[frame], k, point), final, body),
                "from model": judge(place(models[frame], old, point), final, body),
                "body": body,
            }
        )
t = pd.DataFrame(rows)
t.to_csv(folder / f"{name}-compared.csv", index=False)


def summary(t, by, column):
    distance = pd.to_numeric(t[column], errors="coerce")
    out = t.assign(d=distance).groupby(by).d
    return pd.DataFrame(
        {
            "points": out.size(),
            "both placed": out.count(),
            "within 0.10": out.apply(lambda d: (d <= 0.1).sum()),
            "over 0.25": out.apply(lambda d: (d > 0.25).sum()),
            "median": out.median().round(3),
        }
    )


for by, column in (("source", "from draft"), ("model", "from model")):
    print(f"== {column}, by {by}")
    print(summary(t, by, column).to_string())
    print(summary(t, [by, "point"], column).to_string())
    other = t[pd.to_numeric(t[column], errors="coerce").isna()]
    print(other.groupby([by, column]).size().to_string())
moved = pd.to_numeric(t["from draft"], errors="coerce")
print(t[(moved > 0.1) | moved.isna()].drop(columns=["body"]).to_string())
