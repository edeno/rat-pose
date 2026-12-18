"""Ways to place the middle of a curved tail, scored by how much the tail bends."""

import numpy as np
import pandas as pd

from rat_pose import coco
from rat_pose.splits import hold_out_practice_rigs, load_split_config

ENDS = ["tailBase", "tailMid", "tailTip"]


def parts(b, m, t):
    """Chord length, m along and beside the chord, circle centre beside it."""
    d = t - b
    n = np.hypot(*d.T)
    u = d / n[:, None]
    v = np.c_[-u[:, 1], u[:, 0]]
    a, s = ((m - b) * u).sum(1), ((m - b) * v).sum(1)
    with np.errstate(all="ignore"):
        k = (a**2 + s**2 - a * n) / (2 * s)
    return n, v, a, s, k


def middles(b, m, t, c):
    n, v, a, s, k = parts(b, m, t)
    chord, r = (b + t) / 2, np.hypot(n / 2, k)
    small = chord + v * (np.sign(s) * (n / 2) ** 2 / (r + np.abs(k)))[:, None]
    big = chord + v * (np.sign(s) * (r + np.abs(k)))[:, None]
    seen, inside = c >= 0.3, (a > 0.05 * n) & (a < 0.95 * n)
    over = s * k > 0  # more than a half circle
    flat = np.abs(s) <= 1e-6 * n
    far = np.maximum(a - n, -a) > 0.05 * n  # beyond an end
    out = {"own point": m, "straight": chord}

    def pick(first, over_half, outside):
        q = np.where((flat | ~seen)[:, None], chord, first)
        q = np.where((seen & ~flat & over & inside)[:, None], over_half, q)
        return np.where((seen & ~flat & ~inside)[:, None], outside, q)

    out["now"] = pick(small, chord, chord)
    out["own past half"] = pick(small, m, chord)
    out["own past half or end"] = pick(small, m, m)
    wide = np.where((over & (s**2 > (0.25 * n) ** 2))[:, None], m, chord)
    out["own if well off line"] = pick(small, m, wide)
    out["big arc"] = pick(small, big, chord)
    out["big arc, own past end"] = pick(small, big, np.where(far[:, None], m, big))
    return out


images = pd.read_parquet("data/images.parquet")
points = pd.read_parquet("data/points.parquet")
lengths = coco.body_lengths(images, points)
placed = points[points.state == "placed"].drop_duplicates(["image_id", "keypoint"])
held = hold_out_practice_rigs(images, load_split_config())
for name, im, run in (
    (
        "left-out rigs",
        held[held.split == "val"],
        "practice_vary_room/val/pose030_finder010_practice_room",
    ),
    (
        "validation rats",
        images[images.split == "val"],
        "all296/val/pose030_finder010_room",
    ),
):
    found = pd.read_parquet(f"runs/shared/{run}/predictions.parquet")
    pick = lambda t, k: t[t.keypoint == k].set_index("image_id").reindex(im.image_id)
    p, q = ([pick(t, k) for k in ENDS] for t in (found, placed))
    size = np.array(
        [
            lengths.get((r.animal, r.environment, r.width, r.height), np.nan)
            for r in im.itertuples()
        ],
        float,
    )
    ok = (
        np.isfinite(size)
        & (np.minimum(p[0].confidence, p[2].confidence) >= 0.5).to_numpy()
    )
    ok &= np.all([x.x.notna() for x in q], axis=0)
    b, m, t, B, M, T = (x[["x", "y"]].to_numpy(float)[ok] for x in (*p, *q))
    size, c = size[ok], p[1].confidence.to_numpy()[ok]
    bend = np.hypot(*(M - (B + T) / 2).T) / np.hypot(*(T - B).T)
    sets = {
        "all": bend >= 0,
        "<.1": bend < 0.1,
        ".1-.2": (bend >= 0.1) & (bend < 0.2),
        ".2-.3": (bend >= 0.2) & (bend < 0.3),
        ".3-.5": (bend >= 0.3) & (bend < 0.5),
        ">.5": bend >= 0.5,
    }
    print(
        f"\n{name}: within .10 / over .25 of a body length, by bend "
        + ", ".join(f"{k} n={v.sum()}" for k, v in sets.items())
    )
    for way, at in middles(b, m, t, c).items():
        e = np.hypot(*(at - M).T) / size
        print(
            f"  {way:24s}"
            + "  ".join(
                f"{np.mean(e[v] <= 0.1):4.0%}/{np.mean(e[v] > 0.25):3.0%}"
                if v.any()
                else "   -    "
                for v in sets.values()
            )
        )
