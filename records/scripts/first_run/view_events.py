"""Draw the frame before and the frame of some checks that failed (check_tracks.py)."""

import sys

import cv2
import numpy as np
import pandas as pd

OUT = sys.argv[1]
PICK = [
    ("SC131", "tailBase jumps", 8),
    ("SC131", "greenLED jumps", 4),
    ("SC131", "LEDs over", 2),
    ("20250804", "tailBase jumps", 3),
    ("SC142", "tailBase jumps", 3),
]
events = pd.read_csv("runs/tracks/first/events.csv")
W, rows = 300, []
colors = {
    "greenLED": (0, 255, 0),
    "redLED": (0, 0, 255),
    "tailBase": (255, 255, 0),
    "tailMid": (255, 0, 255),
}
for video, check, n in PICK:
    e = events[events.video.str.contains(video) & events.check.str.startswith(check)]
    e = e.iloc[np.linspace(0, len(e) - 1, min(n, len(e))).astype(int)]
    t = pd.read_parquet(f"runs/tracks/first/{e.video.iloc[0]}.parquet").set_index(
        ["image_id", "keypoint"]
    )
    film = cv2.VideoCapture(f"runs/tracks/first/{e.video.iloc[0]}.mp4")
    for f in e["first"]:
        shown = [t.loc[k].loc[list(colors)] for k in (f - 1, f)]
        xy = pd.concat(shown).query("confidence >= .5")[["x", "y"]]
        mid, half = (xy.min() + xy.max()) / 2, int((xy.max() - xy.min()).max() / 2 + 35)
        pair = []
        for k, p in zip((f - 1, f), shown, strict=True):
            film.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            image = cv2.copyMakeBorder(film.read()[1], *[half] * 4, cv2.BORDER_CONSTANT)
            x0, y0 = int(mid.x), int(mid.y)
            a = cv2.resize(image[y0 : y0 + 2 * half, x0 : x0 + 2 * half], (W, W))
            a = cv2.convertScaleAbs(a, alpha=1.8, beta=20)
            for name, r in p.iterrows():
                if r.confidence >= 0.5:
                    at = (
                        int((r.x - x0 + half) * W / 2 / half),
                        int((r.y - y0 + half) * W / 2 / half),
                    )
                    cv2.circle(a, at, 7, colors[name], 2)
                    cv2.putText(
                        a,
                        f"{r.confidence:.2f}",
                        (at[0] + 8, at[1]),
                        0,
                        0.42,
                        colors[name],
                        1,
                    )
            cv2.putText(
                a, f"{video} {check[:8]} {k}", (4, 14), 0, 0.42, (255, 255, 255), 1
            )
            pair.append(a)
        rows.append(np.hstack(pair))
rows += [np.zeros_like(rows[0])] * (-len(rows) % 3)
cv2.imwrite(
    OUT, np.vstack([np.hstack(rows[i : i + 3]) for i in range(0, len(rows), 3)])
)
