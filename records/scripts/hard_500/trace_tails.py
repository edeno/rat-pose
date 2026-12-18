"""Trace the visible tail between its three labels; training frames only.

trace_tails.py PICTURE.png [N]: scores all, draws N by how much the tail bends.
"""

import sys

import cv2
import numpy as np
import pandas as pd
from skimage.filters import sato
from skimage.graph import route_through_array

KEYS = ["tailBase", "tailMid", "tailTip"]
SIDE = 96  # px, tail's extent after scaling


def follow(ridge, at):
    """Cheapest path along a ridge image, its strength, and the first leg's length."""
    ridge = np.clip(ridge / max(np.quantile(ridge, 0.98), 1e-6), 0, 1)
    cost = 1 / (0.05 + ridge)
    legs = [
        route_through_array(cost, a, b, geometric=True)[0] for a, b in zip(at, at[1:])
    ]
    path = np.array(legs[0] + legs[1][1:], float)
    return path, ridge[tuple(path.astype(int).T)], len(legs[0])


def sharpest_turn(path):
    """Largest change of direction in degrees over a tenth of the tail."""
    q = along(path, np.linspace(0, 1, 21))[0]
    step = np.diff(q, axis=0)
    angle = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    return np.degrees(np.abs(angle[2:] - angle[:-2]).max())


def trace(image, pts):
    """Path through the three points along a thin bright or dark line, (n, 2)."""
    low, high = pts.min(0), pts.max(0)
    reach = max(np.ptp(pts, axis=0).max(), 10)
    pad = 0.35 * reach
    x0, y0 = np.maximum(low - pad, 0).astype(int)
    x1, y1 = (high + pad).astype(int) + 2
    crop = image[y0:y1, x0:x1]
    zoom = np.clip(SIDE / reach, 1, 4)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 0]
    lab = cv2.resize(lab, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    grey = np.log1p(lab.astype(float))
    at = np.round((pts - (x0, y0)) * zoom).astype(int)[:, ::-1]
    at = np.clip(at, 0, np.array(grey.shape) - 1)
    best = None
    for dark in (False, True):  # the tail is lighter or darker than what is under it
        found = follow(sato(grey, sigmas=[2, 3, 4], black_ridges=dark), at)
        if best is None or found[1].mean() > best[1].mean():
            best = found
    path, strength, first = best
    k = np.ones(9) / 9  # smooth out the steps between pixels
    soft = np.c_[
        [np.convolve(np.pad(path[:, i], 4, "edge"), k, "valid") for i in (0, 1)]
    ].T
    return soft[:, ::-1] / zoom + (x0, y0), strength, first


def along(path, shares):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    return np.c_[
        [np.interp(np.array(shares) * s[-1], s, path[:, i]) for i in (0, 1)]
    ].T, s


if __name__ == "__main__":
    images = pd.read_parquet("data/images.parquet").set_index("image_id")
    points = pd.read_parquet("data/points.parquet")
    points = points[(points.state == "placed") & points.keypoint.isin(KEYS)]
    wide = (
        points.drop_duplicates(["image_id", "keypoint"])
        .pivot(index="image_id", columns="keypoint", values=["x", "y"])
        .dropna()
    )
    wide = wide[images.split.reindex(wide.index) == "train"]
    rows, kept = [], {}
    for image_id, r in wide.iterrows():
        pts = np.array([[r["x", k], r["y", k]] for k in KEYS])
        if np.ptp(pts, axis=0).max() < 10:
            continue
        path, strength, n = trace(cv2.imread(images.path[image_id]), pts)
        half, s = along(path, [0.5])
        chord = np.hypot(*(pts[2] - pts[0]))
        rows.append(
            (
                image_id,
                images.animal[image_id],
                np.hypot(*(pts[1] - (pts[0] + pts[2]) / 2)) / max(chord, 1),
                strength.mean(),
                np.mean(strength < 0.2),
                s[n - 1] / s[-1],
                s[-1] / (np.hypot(*(pts[1] - pts[0])) + np.hypot(*(pts[2] - pts[1]))),
                s[-1],
                sharpest_turn(path),
            )
        )
        kept[image_id] = path, pts
    t = pd.DataFrame(
        rows,
        columns="image_id animal bend strength faint middle longer length turn".split(),
    )
    t["ok"] = (
        (t.strength > 0.6)
        & (t.faint < 0.15)
        & t.middle.between(0.38, 0.62)
        & (t.longer < 1.3)
        & (t.turn < 75)
    )
    t.to_parquet("runs/tail_traces.parquet")
    t["kind"] = pd.cut(t.bend, [-1, 0.1, 0.2, 0.3, 0.5, 99]).astype(str)
    print(
        t.groupby("kind")
        .agg(
            n=("bend", "size"),
            strength=("strength", "median"),
            faint=("faint", "median"),
            middle=("middle", "median"),
            middle_sd=("middle", "std"),
            longer=("longer", "median"),
            longer_95=("longer", lambda v: v.quantile(0.95)),
        )
        .round(2)
    )
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    show = pd.concat(
        [
            g.sample(min(len(g), n // 4), random_state=0)
            for k, g in t.groupby("kind")
            if k != "(-1.0, 0.1]"
        ]
    )
    tiles = []
    for r in show.itertuples():
        path, pts = kept[r.image_id]
        image = cv2.imread(images.path[r.image_id])
        R = int(max(np.ptp(path, axis=0).max() * 0.7, 20))
        cx, cy = ((path.min(0) + path.max(0)) / 2).astype(int)
        c = cv2.copyMakeBorder(image, R, R, R, R, cv2.BORDER_CONSTANT)[
            cy : cy + 2 * R, cx : cx + 2 * R
        ]
        c = cv2.resize(c, (240, 240), interpolation=cv2.INTER_CUBIC)
        c = np.clip(c * max(1, min(4, 90 / max(c.mean(), 1))), 0, 255).astype("uint8")
        raw, z = c.copy(), 240 / (2 * R)
        f = lambda q: np.round((q - (cx - R, cy - R)) * z).astype(int)
        cv2.polylines(c, [f(path).reshape(-1, 1, 2)], False, (255, 255, 0), 1)
        for q in pts:
            cv2.circle(c, tuple(map(int, f(q))), 5, (0, 255, 255), 1)
        for q in along(path, [0.25, 0.75])[0]:
            cv2.drawMarker(
                c, tuple(map(int, f(q))), (255, 0, 255), cv2.MARKER_CROSS, 12, 2
            )
        cv2.putText(
            c,
            f"{r.animal} bend {r.bend:.2f} {'ok' if r.ok else 'DROP'}",
            (3, 12),
            0,
            0.38,
            (255, 255, 255),
            1,
        )
        tiles.append(np.hstack([c, raw]))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(
        sys.argv[1],
        np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]),
    )
