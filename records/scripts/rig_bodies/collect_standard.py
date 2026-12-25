"""Collect one labeller's added body points for some batches and check where they lie.

usage: collect_standard.py BATCH...   (from the repository, PYTHONPATH=src)

Reads runs/rig_bodies/BATCH/a/out/*labels.json, turns crop pixels into image pixels and
writes runs/rig_bodies/BATCH/labels.csv (image_id, keypoint, state, x, y, confidence,
note, animal, environment). Prints, by point, how many were placed and where they lie
along and across the line from the lights to people's tail base, beside the same for
people's labels of that point in the training rigs (runs/label_places/places.parquet).
Draws every frame with people's points (crosses) and the labeller's (circles) in
runs/rig_bodies/BATCH/sheets.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from rat_pose.build import read_dataset
from rat_pose.drafting import Crop, parse_draft

ADDED = "nose earL earR spine1 spine2 hindJointL hindJointR tailMid tailTip".split()
KNOWN = ["greenLED", "redLED_C", "tailBase"]
root = Path("runs/rig_bodies")
images, points, _ = read_dataset(Path("data-final"))
paths = images.set_index("image_id").path
people = points[(points.state == "placed") & points.keypoint.isin(KNOWN)]
people = people.pivot_table(index="image_id", columns="keypoint", values=["x", "y"])

tables = []
for batch in sys.argv[1:]:
    key = json.loads((root / batch / "key.json").read_text())
    frames, notes = {}, {}
    for file in sorted((root / batch / "a/out").glob("*labels.json")):
        made = json.loads(file.read_text())
        if set(made["frames"]) & set(frames):
            raise ValueError(f"{file}: frames labelled twice")
        frames |= made["frames"]
        notes |= made.get("notes", {})
    crops = {
        name[1:]: Crop(k["x"], k["y"], k["side"], k["size"]) for name, k in key.items()
    }
    table = parse_draft(json.dumps({"frames": frames}), crops)
    if set(table.keypoint) != set(ADDED) or len(table) != len(ADDED) * len(crops):
        raise ValueError(f"{batch}: not nine points a frame")
    table["note"] = table.image_id.map(notes)
    about = pd.DataFrame(key).T.loc["a" + table.image_id]
    table["image_id"] = about.image_id.to_numpy()
    table["animal"] = about.animal.to_numpy()
    table["environment"] = about.environment.to_numpy()
    table["body_length"] = about.body_length.to_numpy(float)
    table["batch"] = batch
    table.drop(columns="batch").to_csv(root / batch / "labels.csv", index=False)
    tables.append(table)
labels = pd.concat(tables, ignore_index=True)

known = people.loc[labels.image_id]
leds = np.stack(
    [known[["x", "y"]].xs(k, axis=1, level=1).to_numpy() for k in KNOWN[:2]]
)
led = np.nanmean(leds, axis=0)  # the one light where a rat wears one
axis = known[["x", "y"]].xs("tailBase", axis=1, level=1).to_numpy() - led
length = np.linalg.norm(axis, axis=1)
unit = axis / length[:, None]
d = labels[["x", "y"]].to_numpy() - led
labels["along"] = (d * unit).sum(1) / length
labels["across"] = (-d[:, 0] * unit[:, 1] + d[:, 1] * unit[:, 0]) / length

pd.set_option("display.width", 250)
placed = labels[labels.state == "placed"]
share = labels.assign(placed=labels.state == "placed")
print(
    share.pivot_table(
        index="keypoint", columns="environment", values="placed", aggfunc="sum"
    )
)
print(f"frames: {labels.groupby('environment').image_id.nunique().to_dict()}")
ours = placed.groupby(["environment", "keypoint"])[["along", "across"]].agg(
    ["median", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)]
)
print(ours.round(2).to_string())
theirs = pd.read_parquet("runs/label_places/places.parquet")
theirs = theirs[(theirs.split == "train") & theirs.point.isin(ADDED)]
print("people, training rigs:")
print(
    theirs.groupby("point")[["along", "across"]]
    .agg(["median", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)])
    .round(2)
    .to_string()
)

palette = (
    "#ff40ff #40a0ff #ffa040 #ffffff #a0ffa0 #80c0ff #ffd080 #c0c0c0 #ffff40".split()
)
colours = dict(zip(ADDED, palette, strict=True))
for batch, of_batch in labels.groupby("batch"):
    sheets = root / batch / "sheets"
    sheets.mkdir(exist_ok=True)
    for n, (image_id, part) in enumerate(of_batch.groupby("image_id", sort=False)):
        first = part.iloc[0]
        given = people.loc[image_id]
        spots = np.array([[given["x"][k], given["y"][k]] for k in KNOWN])
        side = 3.6 * first.body_length
        middle = np.nanmean(np.vstack([spots, part[["x", "y"]].to_numpy()]), axis=0)
        crop = Crop(*(middle - side / 2), side=side, size=1000)
        picture = crop.render(Image.open(paths[image_id]))
        draw = ImageDraw.Draw(picture)
        for name, spot in zip(KNOWN, spots, strict=True):
            if not np.isnan(spot[0]):
                x, y = crop.from_image([spot])[0]
                draw.line([x - 6, y - 6, x + 6, y + 6], fill="#ff4040", width=1)
                draw.line([x - 6, y + 6, x + 6, y - 6], fill="#ff4040", width=1)
                draw.text((x + 8, y + 4), name, fill="#ff4040")
        for p in part[part.state == "placed"].itertuples():
            x, y = crop.from_image([[p.x, p.y]])[0]
            draw.ellipse(
                [x - 5, y - 5, x + 5, y + 5], outline=colours[p.keypoint], width=2
            )
            draw.text((x + 7, y - 12), p.keypoint, fill=colours[p.keypoint])
        hidden = " ".join(part.keypoint[part.state == "hidden"])
        draw.text(
            (20, 960),
            f"{n:03d} {first.environment} {first.animal}  hidden: {hidden}",
            fill="white",
        )
        draw.text((20, 975), str(first.note)[:160], fill="white")
        picture.save(sheets / f"{n:03d}.png")
