"""Find moments where an LED is covered or tilted, or where its light shows elsewhere.

Writes ``runs/mining/lights.csv``: video, frame, why (covered, tilted, reflection), body.
Uses the stored tracks of `practice_vary`, and once a second the picture itself.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

EVERY = 30  # frames between the pictures that are searched for coloured light
STEADY = 0.3  # light at one place in this share of the pictures belongs to the room


def coloured(picture):
    """Bright patches that are clearly green or clearly red."""
    b, g, r = (picture[..., i].astype(int) for i in range(3))
    green = (g > 130) & (g - r > 50)
    red = (r > 130) & (r - g > 60) & (r - b > 40)
    return green | red


def search(video):
    t = pd.read_parquet(f"runs/mining/{video}.parquet")
    x, y, c = (
        t.pivot(index="image_id", columns="keypoint", values=v)
        for v in ("x", "y", "confidence")
    )
    two = ["greenLED", "redLED"]
    if c.redLED.median() < 0.5 or c.greenLED.median() < 0.5:
        return pd.DataFrame(), (video, "not a green and red pair")
    sx, sy = x.where(c >= 0.5), y.where(c >= 0.5)
    hx, hy = sx[two].mean(axis=1), sy[two].mean(axis=1)
    body = np.hypot(sx.tailBase - hx, sy.tailBase - hy).quantile(0.75)
    if not np.isfinite(body):
        body = t.groupby("image_id")[["box_w", "box_h"]].first().max(axis=1).median()
    apart = np.hypot(x.greenLED - x.redLED, y.greenLED - y.redLED)
    both = (c[two] >= 0.5).all(axis=1)
    usual = apart[both].median()
    one = (c[two].min(axis=1) < 0.3) & (
        (c[two].max(axis=1) >= 0.6) | (c.tailBase >= 0.6)
    )
    rows = [(f, "covered") for f in x.index[one]]
    rows += [(f, "tilted") for f in x.index[both & (apart < 0.5 * usual)]]

    film = cv2.VideoCapture(f"runs/mining/{video}.mp4")
    masks, at = [], []
    for f in range(len(x)):
        if not film.grab():
            break
        if f % EVERY == 0:
            masks.append(coloured(film.retrieve()[1]))
            at.append(f)
    share = ndimage.maximum_filter(np.mean(masks, axis=0), 7)
    for f, mask in zip(at, masks, strict=True):
        if not np.isfinite(hx.get(f, np.nan)):
            continue
        label, n = ndimage.label(mask & (share < STEADY), np.ones((3, 3)))
        if not n:
            continue
        area = ndimage.sum_labels(np.ones_like(label), label, range(1, n + 1))
        centre = np.array(ndimage.center_of_mass(label > 0, label, range(1, n + 1)))
        far = np.hypot(centre[:, 1] - hx[f], centre[:, 0] - hy[f]) / body
        if ((area >= 12) & (far > 0.5) & (far < 3)).any():
            rows.append((f, "reflection"))
    d = pd.DataFrame(rows, columns=["frame", "why"]).assign(video=video, body=body)
    counts = d.why.value_counts()
    return d, (
        video,
        *(int(counts.get(w, 0)) for w in ("covered", "tilted", "reflection")),
    )


if __name__ == "__main__":
    videos = [f.stem for f in sorted(Path("runs/mining").glob("*.parquet"))]
    with ProcessPoolExecutor(12) as pool:
        found, summary = zip(*pool.map(search, videos), strict=True)
    pd.concat(found).to_csv("runs/mining/lights.csv", index=False)
    print("video covered tilted reflection")
    for s in summary:
        print(*s)
