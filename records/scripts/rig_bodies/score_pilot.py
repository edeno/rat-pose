"""Do two blind labellers agree on a batch of frames, and with people where people labelled?

usage: score_pilot.py [NAME]   (from the repository, PYTHONPATH=src:records/scripts/rig_bodies)

NAME is the batch in runs/rig_bodies (default pilot). A pair of points agrees when they are
within a tenth of a body length. Writes pairs.csv and one sheet per frame in sheets/ there,
with both labellers' points (a: circles, b: squares) and people's (crosses).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from split import POINTS

from rat_pose.build import read_dataset
from rat_pose.drafting import Crop, parse_draft

out = Path("runs/rig_bodies") / (sys.argv[1] if len(sys.argv) > 1 else "pilot")
key = json.loads((out / "key.json").read_text())
images, points, _ = read_dataset(Path("data-final"))
paths = images.set_index("image_id").path

drafts = {}
for who in "ab":
    frames, notes = {}, {}
    for file in sorted((out / who / "out").glob("labels-*.json")):
        made = json.loads(file.read_text())
        frames |= made["frames"]
        notes |= made.get("notes", {})
    crops = {
        name[1:]: Crop(k["x"], k["y"], k["side"], k["size"])
        for name, k in key.items()
        if name[0] == who
    }
    table = parse_draft(json.dumps({"frames": frames}), crops)
    table["note"] = table.image_id.map(notes)
    table["image_id"] = [key[who + name]["image_id"] for name in table.image_id]
    drafts[who] = table.set_index(["image_id", "keypoint"])

about = pd.DataFrame(key.values()).drop_duplicates("image_id").set_index("image_id")
pairs = drafts["a"].join(drafts["b"], lsuffix="_a", rsuffix="_b").reset_index()
pairs = pairs.join(about[["animal", "environment", "body_length"]], on="image_id")
people = points.set_index(["image_id", "keypoint"])[["x", "y"]].add_suffix("_people")
pairs = pairs.join(people, on=["image_id", "keypoint"])
for one, other in (("a", "b"), ("a", "people"), ("b", "people")):
    apart = np.hypot(
        pairs[f"x_{one}"] - pairs[f"x_{other}"], pairs[f"y_{one}"] - pairs[f"y_{other}"]
    )
    pairs[f"{one}_{other}"] = apart / pairs.body_length
pairs.to_csv(out / "pairs.csv", index=False)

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
            "agree": int((placed.a_b <= 0.1).sum()),
            "median_apart": placed.a_b.median(),
            "a_right": f"{int((part.a_people <= 0.1).sum())}/{int(part.a_people.notna().sum())}",
            "b_right": f"{int((part.b_people <= 0.1).sum())}/{int(part.b_people.notna().sum())}",
        }
    )
table = (
    pd.DataFrame(rows)
    .set_index(["rig", "point"])
    .loc[lambda t: t.index.get_level_values(1).isin(POINTS)]
)
print(table.round(3).to_string())

sheets = out / "sheets"
sheets.mkdir(exist_ok=True)
colours = dict(
    zip(
        POINTS,
        ["#40ff40", "#ff4040", "#ffff40", "#ff40ff", "#40a0ff", "#ffa040"],
        strict=True,
    )
)
for n, (image_id, part) in enumerate(pairs.groupby("image_id", sort=False)):
    row = about.loc[image_id]
    side = 3.6 * row.body_length
    xy = part[["x_a", "y_a", "x_b", "y_b"]].to_numpy().reshape(-1, 2)
    middle = np.nanmean(xy, axis=0)
    crop = Crop(*(middle - side / 2), side=side, size=1000)
    picture = crop.render(Image.open(paths[image_id]))
    draw = ImageDraw.Draw(picture)
    for p in part.itertuples():
        colour = colours[p.keypoint]
        for who, shape in (("a", draw.ellipse), ("b", draw.rectangle)):
            if getattr(p, f"state_{who}") == "placed":
                x, y = crop.from_image(
                    [[getattr(p, f"x_{who}"), getattr(p, f"y_{who}")]]
                )[0]
                shape([x - 7, y - 7, x + 7, y + 7], outline=colour, width=2)
        if not np.isnan(p.x_people):
            x, y = crop.from_image([[p.x_people, p.y_people]])[0]
            draw.line([x - 8, y - 8, x + 8, y + 8], fill=colour, width=2)
            draw.line([x - 8, y + 8, x + 8, y - 8], fill=colour, width=2)
    legend = "  ".join(POINTS)
    draw.text(
        (20, 975),
        f"{n:02d} {row.environment} {row.animal}   a: circle, b: square, people: cross",
        fill="white",
    )
    for j, name in enumerate(POINTS):
        draw.text((20 + 130 * j, 960), name, fill=colours[name])
    picture.save(sheets / f"{n:02d}.png")
