"""Draw old (red) and new (green) boxes where they differ: view_paths.py VIDEO OUT.jpg [N]"""

import sys

import cv2
import numpy as np
import pandas as pd

video, out, n = sys.argv[1], sys.argv[2], int((sys.argv[3:] or [48])[0])
table = pd.read_parquet(f"runs/boxes/{video}.parquet").set_index(["frame", "rank"])
path = np.load(f"runs/boxes/{video}.npy")
found = set(table.index.get_level_values(0))
changed = np.array(
    [f for f in range(len(path)) if path[f] != (0 if f in found else -1)]
)
moments = np.split(changed, np.flatnonzero(np.diff(changed) > 30) + 1)
print([(int(m[0]), int(m[-1]), len(m), int((path[m] < 0).sum())) for m in moments])
want = {
    int(m[int(q * (len(m) - 1))])
    for m in moments
    for q in ((0.5,) if len(m) < 8 else (0.1, 0.4, 0.6, 0.9))
}
want, tiles = sorted(want)[:n], []
film = cv2.VideoCapture(f"runs/tracks/first/{video}.mp4")
for frame in range(max(want) + 1):
    film.grab()
    if frame not in want:
        continue
    image = film.retrieve()[1]
    image = np.clip(image * max(1, min(4, 70 / max(image.mean(), 1))), 0, 255).astype(
        "uint8"
    )
    text = str(frame)
    for name, rank, colour in (
        ("old", 0, (60, 60, 255)),
        ("new", path[frame], (60, 255, 60)),
    ):
        text += f" {name} none"
        if rank >= 0:
            r = table.loc[(frame, rank)]
            text = text[:-4] + f"{r.score:.2f}"
            cv2.rectangle(
                image, (int(r.x), int(r.y)), (int(r.x + r.w), int(r.y + r.h)), colour, 4
            )
    zoom = 400 / max(image.shape)
    image = cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
    image = cv2.copyMakeBorder(image, 18, 2, 2, 2, cv2.BORDER_CONSTANT)
    cv2.putText(image, text, (2, 13), 0, 0.42, (255, 255, 255), 1)
    tiles.append(image)
while len(tiles) % 9:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(
    out, np.vstack([np.hstack(tiles[i : i + 9]) for i in range(0, len(tiles), 9)])
)
