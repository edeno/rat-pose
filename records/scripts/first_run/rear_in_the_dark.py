"""Are rear points worse where the rat is dark or looks like its surroundings?

Frames from rigs and rats left out of the practice training, pose 30, finder 10.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.metrics import match_rate_at_wrong
from rat_pose.report import common_points, score_run
from rat_pose.splits import hold_out_practice_rigs, load_split_config

RUNS, DATA = Path("runs/shared"), Path("data")
REAR = ["tailBase", "hindJointL", "hindJointR"]
images = pd.read_parquet(DATA / "images.parquet")
images = images[images.split.isin(["train", "val"])]
held = hold_out_practice_rigs(images, load_split_config())
held = held[held.split == "val"]


def points(run):
    (folder,) = (RUNS / run / "val").glob("pose030_finder010*")
    return common_points(score_run(folder, DATA, held, hide_blanks=True))


plain, varied = points("practice"), points("practice_vary")
cut = {
    "plain": match_rate_at_wrong(plain, 0.05).threshold,
    "varied": match_rate_at_wrong(varied, 0.05).threshold,
}
print("columns", list(plain.columns), cut)
labels = pd.read_parquet(DATA / "points.parquet")
labels = labels[(labels.state == "placed") & labels.image_id.isin(held.image_id)]
rows = []
for image_id, p in (
    labels[labels.keypoint == "tailBase"].set_index("image_id").iterrows()
):
    gray = cv2.imread(str(DATA / "images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    x, y = int(p.x), int(p.y)
    a = gray[max(y - 40, 0) : y + 40, max(x - 40, 0) : x + 40]
    if a.size:
        rows.append((image_id, np.median(a), a.std()))
look = pd.DataFrame(rows, columns=["image_id", "light", "contrast"]).set_index(
    "image_id"
)
print(look.describe().round(1).to_string())
for by in ("light", "contrast"):
    group = pd.qcut(look[by], 4, labels=["lowest", "low", "high", "highest"])
    for keys, name in (
        (["tailBase"], "tail base"),
        (REAR[1:], "hips"),
        (["redLED", "greenLED"], "LEDs"),
    ):
        out = {}
        for run, t in (("plain", plain), ("varied", varied)):
            t = t[t.keypoint.isin(keys) & t.image_id.isin(look.index)]
            g = t.image_id.map(group)
            for k, part in t.groupby(g, observed=True):
                hit = (part.confidence >= cut[run]) & (part.error <= 0.10)
                bad = (part.confidence >= cut[run]) & (part.error > 0.25)
                out.setdefault(k, {"points": len(part)})[f"{run} usable"] = round(
                    hit.mean() * 100
                )
                out[k][f"{run} wrong"] = round(bad.mean() * 100, 1)
        print(
            f"\n{name} by {by} around the tail base\n", pd.DataFrame(out).T.to_string()
        )
