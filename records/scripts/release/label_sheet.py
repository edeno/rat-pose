"""Enlarged crops around the rat with the named labels drawn, to compare by eye.

usage: label_sheet.py OUT.png POINT,POINT,... IMAGE_ID...   (PYTHONPATH=src)
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw

from rat_pose.build import read_dataset

data = Path("data-final")
images, points, _ = read_dataset(data)
out, names, ids = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
colour = {
    "greenLED": "lime",
    "redLED_C": "red",
    "head": "yellow",
    "back": "cyan",
    "tailBase": "magenta",
    "nose": "white",
    "forelimbL": "orange",
    "forelimbR": "deepskyblue",
    "hindJointL": "orange",
    "hindJointR": "deepskyblue",
    "spine1": "cyan",
    "spine2": "white",
    "hoodBase": "yellow",
    "earL": "pink",
    "earR": "violet",
}
tiles = []
for i in ids:
    row = images[images.image_id == i].iloc[0]
    im = Image.open(data / row.path).convert("RGB")
    p = points[(points.image_id == i) & (points.state == "placed")]
    c = p[["x", "y"]].mean().to_numpy()
    half = max(60, (p[["x", "y"]].max() - p[["x", "y"]].min()).max() * 0.8)
    box = [c[0] - half, c[1] - half, c[0] + half, c[1] + half]
    scale = 360 / (2 * half)
    tile = im.crop([int(v) for v in box]).resize((360, 360), Image.LANCZOS)
    d = ImageDraw.Draw(tile)
    for _, q in p[p.keypoint.isin(names)].iterrows():
        x, y = (q.x - box[0]) * scale, (q.y - box[1]) * scale
        d.ellipse(
            [x - 4, y - 4, x + 4, y + 4],
            outline=colour.get(q.keypoint, "white"),
            width=2,
        )
    d.text((4, 4), f"{row.animal} {row.environment}", fill="white")
    tiles.append(tile)
cols = 4
rows = -(-len(tiles) // cols)
sheet = Image.new("RGB", (cols * 360, rows * 360))
for n, t in enumerate(tiles):
    sheet.paste(t, ((n % cols) * 360, (n // cols) * 360))
sheet.save(out)
