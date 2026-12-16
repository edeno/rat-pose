"""Do tail base jumps come with low light? Whole videos, so nobody chose the frames."""

import cv2
import numpy as np
import pandas as pd

BODY = {
    "20250804_RS45_02_r1": 129,
    "20251116_SC131_02_r1": 77,
    "20260526_SC142_02_r1": 88,
}
for video, body in BODY.items():
    t = pd.read_parquet(f"runs/tracks/first/{video}.parquet")
    k = t[t.keypoint == "tailBase"].set_index("image_id")
    led = t[t.keypoint == "redLED"].set_index("image_id")
    ok = k.confidence >= 0.5
    jump = np.hypot(k.x.where(ok).diff(), k.y.where(ok).diff()) / body > 0.5
    unsure = k.confidence < 0.5
    n = len(k)
    film = cv2.VideoCapture(f"runs/tracks/first/{video}.mp4")
    rows = []
    for f in range(n):
        if not film.grab():
            break
        if f < 900 or f > n - 900 or not (jump[f] or f % 10 == 0):
            continue
        if not led.confidence[f] >= 0.5:
            continue
        gray = cv2.cvtColor(film.retrieve()[1], cv2.COLOR_BGR2GRAY)
        x, y = int(led.x[f]), int(led.y[f])
        area = gray[max(y - body, 0) : y + body, max(x - body, 0) : x + body]
        rows.append((f, np.median(area), jump[f], unsure[f]))
    r = pd.DataFrame(rows, columns=["frame", "light", "jump", "unsure"])
    plain = r[r.frame % 10 == 0]
    edges = plain.light.quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy()
    bins = np.unique(np.r_[-np.inf, edges[1:-1], np.inf])
    cut = pd.cut(r.light, bins)
    share = plain.groupby(cut[plain.index], observed=True).agg(
        frames=("frame", "size"), unsure=("unsure", "mean")
    )
    share["jumps_per_1000"] = (
        r[r.jump].groupby(cut[r.jump], observed=True).size()
        / (share.frames * 10)
        * 1000
    ).round(1)
    share["unsure"] = (share.unsure * 100).round(1)
    print(f"== {video}\n{share.to_string()}")
