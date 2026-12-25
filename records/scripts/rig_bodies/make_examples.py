"""Labels of some points on frames of the dataset, as examples for labellers.

usage: make_examples.py OUT.png POINT,POINT,... [AGREED.csv ...]
       (from the repository, PYTHONPATH=src)

Eight frames in which all of the points named are placed, or all but one, from as many
rigs as have such frames, cropped 3.5 body lengths wide with the points drawn and named.
Without tables: training frames with people's labels. With tables of points that two
labellers agreed on (collect_pairs.py): frames of those tables, with their points and
people's, but not people's labels of names that were defined anew since
(keypoints.yaml, redefined), which mark the old spot.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from rat_pose.build import read_dataset
from rat_pose.coco import body_lengths, estimate_body_length
from rat_pose.drafting import Crop
from rat_pose.keypoints import REDEFINED

out, names, tables = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
images, points, _ = read_dataset(Path("data-final"))
lengths = body_lengths(images, points)
placed = points[(points.state == "placed") & points.keypoint.isin(names)]
train = images[(images.split == "train") & (images.project_count > 0)]
if tables:
    later = pd.concat([pd.read_csv(table) for table in tables])
    later = later[(later.state == "placed") & later.keypoint.isin(names)]
    placed = placed[~placed.keypoint.isin(REDEFINED)]
    placed = pd.concat([placed, later])[["image_id", "keypoint", "x", "y"]]
    placed = placed.drop_duplicates(["image_id", "keypoint"], keep="last")
    train = images[images.image_id.isin(later.image_id)]
count = placed.groupby("image_id").keypoint.nunique()
train = train.assign(count=train.image_id.map(count)).dropna(subset="count")
train = train[train["count"] >= train["count"].max() - 1].sample(frac=1, random_state=3)
turn = train.groupby("environment").cumcount()  # rigs in turn
examples = train.assign(turn=turn).sort_values("turn", kind="stable").head(8)
palette = (
    "#40ff40 #ff4040 #ffff40 #ff40ff #40a0ff #ffa040 #ffffff #a0ffa0 #ffa0ff".split()
)
palette += "#80c0ff #ffd080 #c0c0c0".split()
colours = dict(zip(names, palette, strict=False))
width, rng = 620, np.random.default_rng(5)
sheet = Image.new("RGB", (4 * width, 2 * width))
for j, row in enumerate(examples.itertuples()):
    labelled = placed[placed.image_id == row.image_id]
    leds = labelled[labelled.keypoint.isin(["greenLED", "redLED_C"])]
    size = (row.width, row.height)
    side = 3.5 * estimate_body_length(lengths, row.animal, row.environment, size)
    middle = leds[["x", "y"]].to_numpy().mean(0) + rng.uniform(-0.1, 0.1, 2) * side
    crop = Crop(*(middle - side / 2), side=side, size=width - 4)
    picture = crop.render(Image.open(row.path))
    draw = ImageDraw.Draw(picture)
    spots = crop.from_image(labelled[["x", "y"]].to_numpy())
    for name, (x, y) in zip(labelled.keypoint, spots, strict=True):
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], outline=colours[name], width=2)
        draw.text((x + 6, y - 5), name, fill=colours[name])
    draw.text((40, 20), str(row.environment), fill="white")
    sheet.paste(picture, ((j % 4) * width, (j // 4) * width))
sheet.save(out)
print(examples[["environment", "animal"]].to_string())
