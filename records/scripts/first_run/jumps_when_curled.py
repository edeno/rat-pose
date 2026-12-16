"""Do tail base jumps come when the rat is curled up? Measured without the tail base."""

import numpy as np
import pandas as pd

BODY = {
    "20250804_RS45_02_r1": 129,
    "20251116_SC131_02_r1": 77,
    "20260526_SC142_02_r1": 88,
}
for video, body in BODY.items():
    t = pd.read_parquet(f"runs/tracks/first/{video}.parquet")
    x, y, c = (
        t.pivot(index="image_id", columns="keypoint", values=v)
        for v in ("x", "y", "confidence")
    )
    x, y = x.where(c >= 0.5), y.where(c >= 0.5)
    n = len(x)
    middle = (x.index > 900) & (x.index < n - 900)
    jump = np.hypot(x.tailBase.diff(), y.tailBase.diff()) / body > 0.5
    # hips are near the rear; the median over 1 s steadies them
    hips = [
        np.hypot(x[h] - x.redLED, y[h] - y.redLED) for h in ("hindJointL", "hindJointR")
    ]
    reach = (
        pd.concat(hips, axis=1)
        .mean(axis=1)
        .rolling(31, center=True, min_periods=5)
        .median()
        / body
    )
    speed = (
        np.hypot(x.redLED.diff(15), y.redLED.diff(15)) / body * 2
    )  # body lengths per s
    g = pd.cut(reach, [0, 0.3, 0.4, 0.5, 0.6, 2])[middle]
    out = pd.DataFrame({"frames": g.groupby(g, observed=True).size()})
    out["jumps_per_1000"] = (
        jump[middle].groupby(g, observed=True).mean() * 1000
    ).round(1)
    out["share_of_jumps"] = (
        jump[middle].groupby(g, observed=True).sum() / jump[middle].sum()
    ).round(2)
    out["share_of_frames"] = (out.frames / middle.sum()).round(2)
    print(
        f"== {video}: hips to red LED in body lengths; jumps {int(jump[middle].sum())}\n{out.to_string()}"
    )
    print(
        f"   speed, body lengths/s: at jumps {speed[middle & jump].median():.2f}, overall {speed[middle].median():.2f}"
    )
