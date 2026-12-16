"""One video with a few tracked clips: whole view on the left, close-up on the right."""

import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

CLIPS = [
    ("20250729_RS45_02_r1", 8050, "1  rs45 fork maze: ordinary running"),
    ("20260526_SC142_02_r1", 15720, "2  sc142 maze: ordinary running"),
    ("20250804_RS45_02_r1", 9930, "3  rs45 open field: watch green LED near the wall"),
    (
        "20251116_SC131_02_r1",
        15000,
        "4  sc131 maze: watch for jumps to the bottom left",
    ),
]
LENGTH, SIDE, SURE = 450, 720, 0.5
COLORS = {
    "greenLED": (0, 255, 0),
    "redLED": (0, 0, 255),
    "nose": (255, 255, 255),
    "earL": (255, 200, 0),
    "earR": (0, 200, 255),
    "hoodBase": (200, 200, 200),
    "spine1": (255, 120, 255),
    "spine2": (255, 120, 255),
    "hindJointL": (255, 200, 0),
    "hindJointR": (0, 200, 255),
    "tailBase": (255, 255, 0),
    "tailMid": (180, 180, 0),
    "tailTip": (120, 120, 0),
}
out = sys.argv[1]
command = f"ffmpeg -y -v error -f rawvideo -pix_fmt bgr24 -s {2 * SIDE}x{SIDE} -r 30 -i - -c:v libx264 -crf 23 -pix_fmt yuv420p {out}"
writer = subprocess.Popen(command.split(), stdin=subprocess.PIPE)
for video, start, title in CLIPS:
    t = pd.read_parquet(f"runs/tracks/first/{video}.parquet")
    t = t[t.image_id.between(start - 100, start + LENGTH + 100)]
    led = t[t.keypoint == "redLED"].set_index("image_id")
    view = pd.DataFrame(
        {"x": led.box_x + led.box_w / 2, "y": led.box_y + led.box_h / 2}
    )
    view = (
        view.rolling(45, center=True, min_periods=1)
        .median()
        .rolling(15, center=True, min_periods=1)
        .mean()
    )
    by = dict(list(t[t.keypoint.isin(COLORS)].groupby("image_id")))
    film = cv2.VideoCapture(f"runs/tracks/first/{video}.mp4")
    film.set(cv2.CAP_PROP_POS_FRAMES, start)
    for f in range(start, start + LENGTH):
        image = cv2.convertScaleAbs(film.read()[1], alpha=1.5, beta=15)
        h, w = image.shape[:2]
        half = 130
        whole = np.zeros((SIDE, SIDE, 3), np.uint8)
        s = SIDE / max(h, w)
        small = cv2.resize(image, (int(w * s), int(h * s)))
        whole[: small.shape[0], : small.shape[1]] = small
        cx, cy = int(view.x[f]), int(view.y[f])
        padded = cv2.copyMakeBorder(image, *[half] * 4, cv2.BORDER_CONSTANT)
        near = cv2.resize(padded[cy : cy + 2 * half, cx : cx + 2 * half], (SIDE, SIDE))
        z = SIDE / (2 * half)
        for r in by[f].itertuples():
            if r.confidence < SURE:
                continue
            cv2.circle(whole, (int(r.x * s), int(r.y * s)), 3, COLORS[r.keypoint], -1)
            u, v = int((r.x - cx + half) * z), int((r.y - cy + half) * z)
            if 0 <= u < SIDE and 0 <= v < SIDE:
                cv2.circle(near, (u, v), 6, COLORS[r.keypoint], 2)
                cv2.putText(
                    near, r.keypoint, (u + 9, v + 4), 0, 0.45, COLORS[r.keypoint], 1
                )
        frame = np.hstack([whole, near])
        cv2.rectangle(frame, (0, SIDE - 34), (2 * SIDE, SIDE), (0, 0, 0), -1)
        cv2.putText(
            frame, f"{title}   frame {f}", (10, SIDE - 11), 0, 0.6, (255, 255, 255), 1
        )
        writer.stdin.write(frame.tobytes())
writer.stdin.close()
print("exit", writer.wait())
