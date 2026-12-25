"""Collect two labellers' body points for some batches and see how far they agree.

usage: collect_pairs.py BATCH...   (from the repository, PYTHONPATH=src)

Reads runs/rig_bodies/BATCH/{a,b}/out/*labels.json, turns crop pixels into image pixels
and writes, in runs/rig_bodies/BATCH: pairs.csv (one row a frame and point with both
labellers' state, x, y, confidence, note and place along and across the line from the
lights to the tail base, and a_b, their distance in body lengths), agreed.csv (the
points both placed within a tenth of a body length, at their mean; columns as the
labels.csv of collect_standard.py) and sheets/ (a: circles, b: squares, people's points:
crosses). Prints, by rig and point, how often the two agree and where the points lie.
The lights and the tail base are people's, or the labellers' agreed ones where people
placed none.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from rat_pose.build import read_dataset
from rat_pose.drafting import Crop, parse_draft

AGREE = 0.1
KNOWN = ["greenLED", "redLED_C", "tailBase"]
root = Path("runs/rig_bodies")
images, points, _ = read_dataset(Path("data-final"))
paths = images.set_index("image_id").path
people = points[(points.state == "placed") & points.keypoint.isin(KNOWN)]
people = people.pivot_table(index="image_id", columns="keypoint", values=["x", "y"])


def read_labeller(batch: str, who: str, key: dict) -> pd.DataFrame:
    """One labeller's points of a batch in image pixels, by image and point."""
    frames, notes = {}, {}
    for file in sorted((root / batch / who / "out").glob("*labels.json")):
        made = json.loads(file.read_text())
        if set(made["frames"]) & set(frames):
            raise ValueError(f"{file}: frames labelled twice")
        frames |= made["frames"]
        notes |= made.get("notes", {})
    crops = {
        name[1:]: Crop(k["x"], k["y"], k["side"], k["size"])
        for name, k in key.items()
        if name[0] == who
    }
    table = parse_draft(json.dumps({"frames": frames}), crops)
    asked = table.groupby("image_id").keypoint.agg(frozenset)
    if asked.nunique() != 1:
        raise ValueError(f"{batch}/{who}: frames differ in their points")
    table["note"] = table.image_id.map(notes)
    table["image_id"] = [key[who + name]["image_id"] for name in table.image_id]
    return table.set_index(["image_id", "keypoint"])


def add_places(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add each labeller's place along and across the line from lights to tail base."""
    ours = pairs[pairs.agree & pairs.keypoint.isin(KNOWN)]
    ours = ours.assign(x=(ours.x_a + ours.x_b) / 2, y=(ours.y_a + ours.y_b) / 2)
    ours = ours.pivot(index="image_id", columns="keypoint", values=["x", "y"])
    given = people.combine_first(ours).reindex(pairs.image_id)
    green, red, tail_xy = (np.c_[given["x"][k], given["y"][k]] for k in KNOWN)
    led = np.nanmean([green, red], axis=0)  # the one light where a rat wears one
    axis = tail_xy - led
    length = np.linalg.norm(axis, axis=1)
    unit = axis / length[:, None]
    for who in "ab":
        d = pairs[[f"x_{who}", f"y_{who}"]].to_numpy() - led
        pairs[f"along_{who}"] = (d * unit).sum(1) / length
        pairs[f"across_{who}"] = (-d[:, 0] * unit[:, 1] + d[:, 1] * unit[:, 0]) / length
    return pairs


tables = []
for batch in sys.argv[1:]:
    key = json.loads((root / batch / "key.json").read_text())
    a, b = (read_labeller(batch, who, key) for who in "ab")
    if set(a.index) != set(b.index):
        raise ValueError(f"{batch}: the two labellers' points differ")
    pairs = a.join(b, lsuffix="_a", rsuffix="_b").reset_index()
    about = pd.DataFrame(key.values()).drop_duplicates("image_id").set_index("image_id")
    pairs = pairs.join(about[["animal", "environment", "body_length"]], on="image_id")
    apart = np.hypot(pairs.x_a - pairs.x_b, pairs.y_a - pairs.y_b)
    pairs["a_b"] = apart / pairs.body_length
    both = (pairs.state_a == "placed") & (pairs.state_b == "placed")
    pairs["agree"] = both & (pairs.a_b <= AGREE)
    pairs = add_places(pairs)
    pairs.to_csv(root / batch / "pairs.csv", index=False)
    agreed = pairs[pairs.agree]
    agreed = agreed.assign(
        state="placed",
        x=(agreed.x_a + agreed.x_b) / 2,
        y=(agreed.y_a + agreed.y_b) / 2,
        confidence=agreed[["confidence_a", "confidence_b"]].min(axis=1),
        note=agreed.note_a,
    )
    columns = "image_id keypoint state x y confidence note animal environment".split()
    agreed[[*columns, "body_length"]].to_csv(root / batch / "agreed.csv", index=False)
    if "path" in about:  # pictures from recordings, most not in the dataset
        paths = paths.combine_first(about.path)
    tables.append(pairs.assign(batch=batch))
pairs = pd.concat(tables, ignore_index=True)
both = (pairs.state_a == "placed") & (pairs.state_b == "placed")

rows = []
for (rig, name), part in pairs.groupby(["environment", "keypoint"]):
    placed = part[both.loc[part.index]]
    rows.append(
        {
            "rig": rig,
            "point": name,
            "frames": len(part),
            "both_placed": len(placed),
            "both_hidden": int(
                ((part.state_a == "hidden") & (part.state_b == "hidden")).sum()
            ),
            "one_each": int((part.state_a != part.state_b).sum()),
            "agree": int(part.agree.sum()),
            "agree_of_placed": part.agree.sum() / max(len(placed), 1) * 100,
            "median_apart": placed.a_b.median(),
        }
    )
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).set_index(["rig", "point"]).round(2).to_string())

long = pd.concat(
    [
        pairs.loc[
            pairs[f"state_{who}"] == "placed",
            ["environment", "keypoint", f"along_{who}", f"across_{who}"],
        ].set_axis(["environment", "keypoint", "along", "across"], axis=1)
        for who in "ab"
    ]
)
long = long[long.keypoint != "tailBase"]
places = long.groupby(["environment", "keypoint"])[["along", "across"]].agg(
    ["median", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9)]
)
print(places.round(2).to_string())

names = sorted(set(pairs.keypoint))
palette = (
    "#ff40ff #40a0ff #ffa040 #ffffff #a0ffa0 #80c0ff #ffd080 #c0c0c0 #ffff40 #40ff40 "
    "#40ffff #ff8080 #b080ff #a06030 #6060ff #90a040"
)
colours = dict(zip(names, palette.split()[: len(names)], strict=True))
for batch, of_batch in pairs.groupby("batch"):
    sheets = root / batch / "sheets"
    sheets.mkdir(exist_ok=True)
    for n, (image_id, part) in enumerate(of_batch.groupby("image_id", sort=False)):
        first = part.iloc[0]
        side = 3.6 * first.body_length
        xy = part[["x_a", "y_a", "x_b", "y_b"]].to_numpy().reshape(-1, 2)
        if image_id in people.index:
            mine = people.loc[image_id]
            spots = {
                k: (mine["x"].get(k, np.nan), mine["y"].get(k, np.nan)) for k in KNOWN
            }
        else:
            spots = {}
        seen = [s for s in spots.values() if not np.isnan(s[0])]
        middle = np.nanmean(np.vstack([xy, *seen]), axis=0)
        crop = Crop(*(middle - side / 2), side=side, size=1000)
        picture = crop.render(Image.open(paths[image_id]))
        draw = ImageDraw.Draw(picture)
        for name, spot in spots.items():
            if not np.isnan(spot[0]):
                x, y = crop.from_image([spot])[0]
                draw.line([x - 6, y - 6, x + 6, y + 6], fill="#ff4040", width=1)
                draw.line([x - 6, y + 6, x + 6, y - 6], fill="#ff4040", width=1)
                draw.text((x + 8, y + 4), name, fill="#ff4040")
        for p in part.itertuples():
            colour = colours[p.keypoint]
            for who, shape in (("a", draw.ellipse), ("b", draw.rectangle)):
                if getattr(p, f"state_{who}") == "placed":
                    spot = [[getattr(p, f"x_{who}"), getattr(p, f"y_{who}")]]
                    x, y = crop.from_image(spot)[0]
                    shape([x - 5, y - 5, x + 5, y + 5], outline=colour, width=2)
                    if who == "a":
                        draw.text((x + 7, y - 12), p.keypoint, fill=colour)
        apart = " ".join(part.keypoint[both.loc[part.index] & ~part.agree])
        draw.text(
            (20, 945),
            f"{n:03d} {first.environment} {first.animal}   a: circle, b: square, "
            f"people: cross   apart: {apart}",
            fill="white",
        )
        draw.text((20, 960), "a: " + str(first.note_a)[:170], fill="white")
        draw.text((20, 975), "b: " + str(first.note_b)[:170], fill="white")
        picture.save(sheets / f"{n:03d}.png")
