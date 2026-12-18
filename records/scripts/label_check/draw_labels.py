"""Draw suspect labels: the plain picture, and the same with the label and the models.

usage: draw_labels.py ROOT RANKED.csv OUT.png KIND FIRST COUNT

Each pair has its row number in RANKED. White ring: label. Yellow cross: where the
models put the point. Small dots: the other labels. Dark pictures are brightened.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.build import read_dataset

SIZE, ACROSS = 165, 6
OTHER = {"greenLED": (0, 255, 0), "redLED_C": (0, 0, 255), "tailBase": (255, 0, 255)}

root, ranked, out, kind = Path(sys.argv[1]), *sys.argv[2:5]
first, count = int(sys.argv[5]), int(sys.argv[6])
images, points, _ = read_dataset(root / "data-next")
images = images.set_index("image_id")
table = pd.read_csv(ranked)
table = table[table.kind == kind].iloc[first : first + count]
points = points[(points.state == "placed") & points.image_id.isin(table.image_id)]
cells = []
for row in table.itertuples():
    image = cv2.imread(images.path[row.image_id])
    labels = points[points.image_id == row.image_id]
    labelled = np.isfinite(row.x_label)
    middle = np.array([row.x, row.y])
    half = 0.8 * row.length
    if labelled:
        label = np.array([row.x_label, row.y_label])
        half = max(half, 0.65 * np.abs(label - middle).max())
        middle = (middle + label) / 2
    half = int(max(half, 40))
    wide = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
    corner = middle.astype(int)
    crop = wide[corner[1] : corner[1] + 2 * half, corner[0] : corner[0] + 2 * half]
    crop = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype(float)
    bright = max(np.percentile(crop, 97), 40)
    crop = (255 * np.clip(crop / bright, 0, 1) ** 0.7).astype(np.uint8)

    def place(x, y, corner=corner, half=half):
        at = (np.array([x, y]) - corner + half) * SIZE / (2 * half)
        return tuple(int(v) for v in at)

    marked = crop.copy()
    for other in labels.itertuples():
        colour = OTHER.get(other.keypoint, (255, 160, 60))
        cv2.circle(marked, place(other.x, other.y), 2, colour, -1)
    if labelled:
        cv2.circle(marked, place(row.x_label, row.y_label), 8, (255, 255, 255), 1)
    cross = place(row.x, row.y)
    cv2.drawMarker(marked, cross, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 1)
    text = f"{row.Index} {row.keypoint} {row.votes:.2f} {images.animal[row.image_id]}"
    pair = np.hstack([crop, marked])
    bar = np.zeros((18, pair.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,) * 3, 1)
    cells.append(cv2.copyMakeBorder(np.vstack([bar, pair]), 2, 2, 2, 2, 0))
while len(cells) % ACROSS:
    cells.append(np.zeros_like(cells[0]))
rows = [np.hstack(cells[i : i + ACROSS]) for i in range(0, len(cells), ACROSS)]
cv2.imwrite(out, np.vstack(rows))
