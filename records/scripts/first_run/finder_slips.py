"""How often does the rat finder leave the rat, and do other saved versions do better?

Run on a GPU. Uses the sc131 track of run `first` (finder 2).
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.predict import run_shared

VIDEO = "20251116_SC131_02_r1"
t = pd.read_parquet(f"runs/tracks/first/{VIDEO}.parquet")
t = t[t.keypoint == "redLED"].set_index("image_id")
cx, cy = t.box_x + t.box_w / 2, t.box_y + t.box_h / 2
# the usual place over 5 s around each frame; a slip is far from it
ux, uy = (c.rolling(151, center=True, min_periods=30).median() for c in (cx, cy))
far = np.hypot(cx - ux, cy - uy) > 250
corner = np.hypot(cx - 60, cy - 720) < 120
inside = (t.index > 900) & (t.index < t.index.max() - 900)
print(
    "frames", len(t), "no box", cx.isna().sum(), "far from usual", (far & inside).sum()
)
spots = pd.DataFrame({"x": cx, "y": cy, "score": t.box_score})[far & inside]
print(
    spots.assign(x=(spots.x // 60) * 60, y=(spots.y // 60) * 60)
    .groupby(["x", "y"])
    .score.agg(["size", "median"])
    .sort_values("size", ascending=False)
    .head(8)
)
chosen = spots.index.to_numpy()
rng = np.random.default_rng(0)
some = np.sort(rng.choice(chosen, min(150, len(chosen)), replace=False))
easy = np.sort(rng.choice(t.index[~far & inside], 150, replace=False))
out = Path("runs/tracks/finder_slips")
out.mkdir(exist_ok=True)
film = cv2.VideoCapture(f"runs/tracks/first/{VIDEO}.mp4")
rows = []
for kind, frames in (("slip", some), ("easy", easy)):
    for f in frames:
        film.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        path = out / f"{f:06}.png"
        cv2.imwrite(str(path), film.read()[1])
        rows.append((f"{f}", str(path.resolve()), kind, ux[f], uy[f]))
images = pd.DataFrame(rows, columns=["image_id", "path", "kind", "ux", "uy"])
for run, finders in (("first", (2, 4, 6, 8)), ("room", (2, 6, 10))):
    folder = Path("runs/shared") / run
    pose = sorted((folder / "pose/train").glob("snapshot-*.pt"))[0]
    for finder in finders:
        (file,) = (folder / "detector/train").glob(f"*-{finder:03}.pt")
        p = run_shared(
            images, folder / "pose/train/pytorch_config.yaml", pose, file, "cuda:0"
        )
        p = p[p.keypoint == "redLED"].merge(images, on="image_id")
        d = np.hypot(p.box_x + p.box_w / 2 - p.ux, p.box_y + p.box_h / 2 - p.uy)
        ok = (d < 250).groupby(p.kind).mean().round(2).to_dict()
        print(run, "finder", finder, "box near the rat's usual place:", ok, flush=True)
