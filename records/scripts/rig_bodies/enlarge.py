"""Enlarge part of a crop for a labeller, with marks in the crop's own pixels.

usage: enlarge.py FRAME X0 Y0 X1 Y1 OUT [BRIGHTER] [NAME:X:Y ...]

Run from the labelling folder. Shows crops/FRAME.png between (X0, Y0) and (X1, Y1),
enlarged to about 1000 pixels, saved as out/OUT.png. BRIGHTER below 1 lightens dark
parts (0.6 is a good start). NAME:X:Y draws a point you chose, in crop pixels, so you
can check it. Marks along the edges are every 10 crop pixels, numbered every 50.
"""

import sys

from PIL import Image, ImageDraw

frame, x0, y0, x1, y1 = sys.argv[1], *map(int, sys.argv[2:6])
rest = sys.argv[7:]
gamma = float(rest.pop(0)) if rest and ":" not in rest[0] else 1.0
scale = max(1, round(1000 / max(x1 - x0, y1 - y0)))
picture = Image.open(f"crops/{frame}.png").convert("RGB").crop((x0, y0, x1, y1))
picture = picture.point(lambda v: int(255 * (v / 255) ** gamma))
picture = picture.resize(
    ((x1 - x0) * scale, (y1 - y0) * scale), Image.Resampling.LANCZOS
)
draw = ImageDraw.Draw(picture)
for start, stop, along in ((x0, x1, True), (y0, y1, False)):
    for mark in range(start - start % 10 + 10, stop, 10):
        at, long = (mark - start) * scale, mark % 50 == 0
        end = 14 if long else 6
        draw.line([at, 0, at, end] if along else [0, at, end, at], fill="yellow")
        if long:
            draw.text((at + 2, 14) if along else (16, at - 5), str(mark), fill="yellow")
for point in rest:
    name, x, y = point.split(":")
    px, py = (float(x) - x0 + 0.5) * scale, (float(y) - y0 + 0.5) * scale
    draw.ellipse([px - 6, py - 6, px + 6, py + 6], outline="cyan", width=2)
    draw.text((px + 9, py - 6), name, fill="cyan")
picture.save(f"out/{sys.argv[6]}.png")
