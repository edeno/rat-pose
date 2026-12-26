"""Draw the frames of the fresh test, and guess by colour where the rat is.

usage: pick_fresh_frames.py   (from the repository)

25 random frames of each recording of RIGS, no two within five seconds. The guess is the
place with the most red next to the most green; no model is asked. Writes
runs/rig_bodies/fresh/guess.csv and sheets of the whole pictures, brightened, with the
guess marked, in runs/rig_bodies/fresh/whole, to be judged by eye (by_hand.csv there,
with columns recording, frame, x, y, overrules a guess; empty x: no rat).
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

FRAMES, APART, SEED = 25, 150, 2612
RIGS = {  # recording: rig, body length in pixels as in the earlier test
    "20210720_archibald_02_r1": ("fan-maze", 88),
    "20181022_bernard_04_r2": ("fan-maze", 88),
    "20221016_eliot_04_Seq2Session2": ("spoke-maze", 98),
    "20230605_haydn_02_Rev3Session1": ("spoke-maze", 98),
    "20231107_SC1003_06_r3": ("haight-both", 85),
    "20250316_SC95_04_r2": ("haight-both", 85),
}
out = Path("runs/rig_bodies/fresh")
(out / "whole").mkdir(parents=True, exist_ok=True)


def lights(picture: np.ndarray) -> tuple[int, int]:
    """The place with red and green (or blue-green) light close together."""
    b, g, r = cv2.split(picture.astype(np.float32))
    red = np.clip(r - np.maximum(g, b), 0, None) * (r > 120)
    green = np.clip(g - r, 0, None) * (g > 100)
    near = [cv2.GaussianBlur(np.minimum(c, 80), (0, 0), 12) for c in (red, green)]
    y, x = np.unravel_index(np.sqrt(near[0] * near[1]).argmax(), red.shape)
    return int(x), int(y)


rows = []
for number, (recording, (rig, length)) in enumerate(RIGS.items()):
    file = Path(f"runs/tracks/fresh/{recording}.mp4")
    film = cv2.VideoCapture(str(file))
    total = 0
    while film.grab():
        total += 1
    frames: list[int] = []
    for frame in np.random.default_rng([SEED, number]).permutation(total):
        if all(abs(frame - other) >= APART for other in frames):
            frames.append(int(frame))
        if len(frames) == FRAMES:
            break
    film, at, tiles = cv2.VideoCapture(str(file)), 0, []
    for frame in sorted(frames):
        while at < frame:
            film.grab()
            at += 1
        ok, picture = film.read()
        at += 1
        if not ok:
            raise ValueError(f"{file}: no frame {frame}")
        x, y = lights(picture)
        rows.append(
            (str(file), recording, recording.split("_")[1].lower(), rig, length)
        )
        rows[-1] += (frame, x, y)
        shown = (np.sqrt(picture / 255) * 255).astype(np.uint8)
        side = 110
        framed = cv2.copyMakeBorder(shown, *[side] * 4, cv2.BORDER_CONSTANT)
        close = cv2.resize(framed[y : y + 2 * side, x : x + 2 * side], (330, 330))
        cv2.circle(shown, (x, y), 45, (0, 255, 255), 3)
        shown = cv2.resize(shown, (round(330 * shown.shape[1] / shown.shape[0]), 330))
        tile = np.hstack([shown, close])
        cv2.putText(tile, str(frame), (6, 24), 0, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.copyMakeBorder(tile, 3, 3, 3, 3, cv2.BORDER_CONSTANT))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 2)
    for page in range(0, len(tiles), 10):
        part = tiles[page : page + 10]
        sheet = np.vstack([np.hstack(part[i : i + 2]) for i in range(0, len(part), 2)])
        cv2.imwrite(str(out / "whole" / f"{recording}-{page // 10}.jpg"), sheet)
    print(recording, total, "frames", flush=True)
columns = "file recording animal environment body_length frame x y".split()
pd.DataFrame(rows, columns=columns).to_csv(out / "guess.csv", index=False)
