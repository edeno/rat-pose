"""Agreed labels drawn beside an unmarked copy, enlarged, to see what each point covers.

usage: view_agreed.py OUT RIG,RIG|all PER_SHEET BATCH... [need=POINT,POINT]
       (from the repository, PYTHONPATH=src)

Writes OUT-N.jpg. Each frame of runs/rig_bodies/BATCH with an agreed body point is shown
brightened, cropped to its agreed points and people's lights; with need=, only frames
with one of these points.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.build import read_dataset

COLOURS = {  # blue, green, red
    "greenLED": (0, 255, 0),
    "redLED_C": (0, 0, 255),
    "nose": (255, 255, 255),
    "earL": (255, 200, 0),
    "earR": (255, 100, 0),
    "spine1": (0, 255, 255),
    "spine2": (0, 200, 200),
    "spine3": (0, 160, 160),
    "spine4": (0, 120, 120),
    "hindJointL": (255, 0, 255),
    "hindJointR": (200, 0, 120),
    "tailBase": (0, 140, 255),
    "tailMid": (0, 255, 160),
    "tailTip": (255, 255, 0),
}
SIDE, COLUMNS = 480, 2
out, rigs, per_sheet = sys.argv[1], sys.argv[2], int(sys.argv[3])
_, points, _ = read_dataset(Path("data-final"))
lights = points[points.keypoint.isin(["greenLED", "redLED_C"])]
lights = lights[lights.state == "placed"][["image_id", "keypoint", "x", "y"]]
batches = [a for a in sys.argv[4:] if "=" not in a]
need = [k for a in sys.argv[4:] if a.startswith("need=") for k in a[5:].split(",")]
tiles = []
for batch in batches:
    folder = Path("runs/rig_bodies") / batch
    key = pd.DataFrame(json.loads((folder / "key.json").read_text()).values())
    key = key.drop_duplicates("image_id").set_index("image_id")
    if "path" not in key:
        paths = pd.read_parquet("data-final/images.parquet").set_index("image_id").path
        key["path"] = paths
    agreed = pd.read_csv(folder / "agreed.csv")[["image_id", "keypoint", "x", "y"]]
    known = lights[lights.image_id.isin(agreed.image_id)]
    both = pd.concat([agreed, known]).drop_duplicates(["image_id", "keypoint"])
    for image_id, rows in both.groupby("image_id"):
        k = key.loc[image_id]
        if need and not rows.keypoint.isin(need).any():
            continue
        if rigs != "all" and k.environment not in rigs.split(","):
            continue
        image = cv2.imread(str(k.path))
        xy = rows[["x", "y"]].to_numpy()
        half = max(np.ptp(xy, axis=0).max() / 2, k.body_length / 2) * 1.2
        corner = (xy.min(0) + xy.max(0)) / 2 - half
        scale = SIDE / (2 * half)
        move = np.float32(
            [[scale, 0, -corner[0] * scale], [0, scale, -corner[1] * scale]]
        )
        crop = cv2.warpAffine(image, move, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
        white = max(np.percentile(crop, 99), 1)
        crop = (np.clip(crop / white, 0, 1) ** 0.6 * 255).astype(np.uint8)
        marked = crop.copy()
        for r in rows.itertuples():
            at = tuple(int(v) for v in (np.array([r.x, r.y]) - corner) * scale)
            cv2.circle(marked, at, 7, COLOURS[r.keypoint], 2, cv2.LINE_AA)
        name = f"{len(tiles)} {image_id[:8]} {k.animal} {k.environment}"
        cv2.putText(crop, name, (5, 18), 0, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.hstack([crop, marked]))
for n in range(0, len(tiles), per_sheet):
    part = tiles[n : n + per_sheet]
    part += [np.zeros_like(tiles[0])] * (-len(part) % COLUMNS)
    rows = [np.hstack(part[i : i + COLUMNS]) for i in range(0, len(part), COLUMNS)]
    cv2.imwrite(f"{out}-{n // per_sheet}.jpg", np.vstack(rows))
print(len(tiles), "frames")
