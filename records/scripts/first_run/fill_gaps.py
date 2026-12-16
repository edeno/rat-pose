"""How well do the frames before and after fill in a tail base that is hidden on purpose?

Truth is the model's own steady, confident tail base, so this is the easy case: the
real gaps come when the rat is curled up, where there is less truth to test on.
"""

import numpy as np
import pandas as pd

BODY = {
    "20250729_RS45_02_r1": 138,
    "20250804_RS45_02_r1": 129,
    "20251116_SC131_02_r1": 77,
    "20260526_SC142_02_r1": 88,
}
LENGTHS = [3, 8, 15, 30, 60, 90]  # frames at 30 per second
N = 1500
rng = np.random.default_rng(0)
results, gaps = [], []
for video, body in BODY.items():
    t = pd.read_parquet(f"runs/tracks/first/{video}.parquet")
    t = t[t.image_id.between(900, t.image_id.max() - 900)]
    x, y, c = (
        t.pivot(index="image_id", columns="keypoint", values=v)
        for v in ("x", "y", "confidence")
    )
    tail = np.c_[x.tailBase, y.tailBase] / body
    hx, hy = (
        x[["redLED", "greenLED"]].mean(axis=1),
        y[["redLED", "greenLED"]].mean(axis=1),
    )
    led_ok = (c.redLED >= 0.6) & (c.greenLED >= 0.6)
    head = np.c_[hx.where(led_ok), hy.where(led_ok)] / body
    step = np.r_[0, np.hypot(*np.diff(tail, axis=0).T)]
    good = (c.tailBase.to_numpy() >= 0.85) & (step < 0.15)
    steady = (
        pd.Series(good)
        .rolling(5, center=True, min_periods=1)
        .min()
        .to_numpy()
        .astype(bool)
    )
    hips = [
        np.hypot(x[h] - x.redLED, y[h] - y.redLED).where(c[h] >= 0.5)
        for h in ("hindJointL", "hindJointR")
    ]
    reach = (
        pd.concat(hips, axis=1)
        .mean(axis=1)
        .rolling(31, center=True, min_periods=5)
        .median()
        / body
    ).to_numpy()
    bad = ~((c.tailBase.to_numpy() >= 0.6) & (step < 0.5))
    edge = np.flatnonzero(np.diff(np.r_[0, bad.astype(int), 0]))
    gaps.append(pd.DataFrame({"video": video, "frames": edge[1::2] - edge[::2]}))
    run = np.r_[0, np.cumsum(steady)]
    for n in LENGTHS:
        starts = np.arange(1, len(tail) - n - 1)
        ok = starts[run[starts + n + 1] - run[starts - 1] == n + 2]
        ok = rng.choice(ok, min(N, len(ok)), replace=False)
        w = (np.arange(1, n + 1) / (n + 1))[None, :, None]
        idx = ok[:, None] + np.arange(n)
        a, b = tail[ok - 1][:, None], tail[ok + n][:, None]
        line = a + (b - a) * w
        miss = np.hypot(*np.moveaxis(line - tail[idx], -1, 0)).max(axis=1)
        off = tail - head  # the rear carried along with the head
        carried = (
            head[idx] + off[ok - 1][:, None] + (off[ok + n] - off[ok - 1])[:, None] * w
        )
        miss_head = np.hypot(*np.moveaxis(carried - tail[idx], -1, 0)).max(axis=1)
        curled = reach[ok + n // 2] < 0.4
        results.append(
            pd.DataFrame(
                {
                    "video": video,
                    "n": n,
                    "line": miss,
                    "with_head": miss_head,
                    "curled": curled,
                }
            )
        )
r = pd.concat(results)
print("worst error inside the gap within 0.10 body length, % of hidden stretches")
for name, p in (("all", r), ("curled up", r[r.curled])):
    g = p.groupby("n")
    print(name)
    print(
        pd.DataFrame(
            {
                "seconds": g.n.first() / 30,
                "tests": g.size(),
                "line_10": g.line.apply(lambda e: (e <= 0.1).mean() * 100),
                "line_25": g.line.apply(lambda e: (e <= 0.25).mean() * 100),
                "head_10": g.with_head.apply(lambda e: (e <= 0.1).mean() * 100),
            }
        )
        .round(1)
        .to_string(index=False)
    )
print(
    r.pivot_table(
        index="n",
        columns="video",
        values="line",
        aggfunc=lambda e: (e <= 0.1).mean() * 100,
    )
    .round(0)
    .to_string()
)
print("\nreal gaps: tail base under 0.6 or a jump")
for v, p in pd.concat(gaps).groupby("video"):
    f = p.frames
    print(
        v,
        "gaps",
        len(f),
        "frames",
        f.sum(),
        "| share of gap frames by gap length (s)",
        {
            k: round(float(f[(f > lo * 30) & (f <= hi * 30)].sum() / f.sum()), 2)
            for k, lo, hi in (
                ("<=.1", 0, 0.1),
                (".1-.5", 0.1, 0.5),
                (".5-1", 0.5, 1),
                ("1-3", 1, 3),
                (">3", 3, 1e9),
            )
        },
    )
