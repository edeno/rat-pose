"""The labels that reviewers called off, for a look at each before it is taken out.

usage: called_off.py OUT DATA REVIEW...      (from the repository, PYTHONPATH=src)

Reads runs/review_answers/REVIEW.csv (the labels as laid out) and the verdicts in
runs/rig_bodies/REVIEW/pack/out. Prints how many spoiled labels were called off and what
was said of the rest. Writes OUT/called_off.csv, one row for each label that was laid
out unspoiled, called off, and is still in use (neither in left_out.csv nor removed or
placed anew in label_corrections.csv), and sheets of them: the bare picture beside one
with the label in red and the reviewer's place in green.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from rat_pose.build import read_dataset
from rat_pose.drafting import Crop

CROP = 5.0 / 800  # body lengths in a crop pixel (make_review.py)
SIDE, ROWS, COLUMNS = 330, 4, 2  # pixels of a picture; tiles down and across a sheet
here = Path(__file__).parent
out, data, reviews = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)

rows = []
for name in reviews:
    laid = pd.read_csv(
        f"runs/review_answers/{name}.csv", dtype={"frame": str}, keep_default_na=False
    )
    said = [
        {"frame": frame, "keypoint": keypoint, "why": ""}
        | {{"x": "to_x", "y": "to_y"}.get(k, k): v for k, v in verdict.items()}
        for file in sorted(
            Path(f"runs/rig_bodies/{name}/pack/out").glob("q*_verdicts.json")
        )
        for frame, points in json.loads(file.read_text()).items()
        for keypoint, verdict in points.items()
    ]
    said = pd.DataFrame(said)
    both = laid.merge(said, on=["frame", "keypoint"], how="left", validate="one_to_one")
    print(
        f"{name}: {len(said)} verdicts, {both.verdict.notna().sum()} of the "
        f"{len(laid)} labels laid out"
    )
    if len(said) != both.verdict.notna().sum():
        raise ValueError(f"{name}: verdicts on labels that were not laid out")
    rows.append(both.assign(review=name))
every = pd.concat(rows, ignore_index=True)
judged = every[every.verdict.notna()]
people = judged.source == "people"
judged = judged.assign(maker=people.map({True: "people", False: "agents"}))
counts = judged.groupby(["review", "planted", "use", "maker"]).verdict.value_counts()
print(counts.unstack(fill_value=0).to_string())

keys = ["image_id", "keypoint"]
off = judged[(judged.planted == "") & (judged.verdict == "off")]
handled = pd.concat(
    [
        pd.read_csv(here / "left_out.csv")[keys],
        pd.read_csv("src/rat_pose/label_corrections.csv")[keys],
    ]
).drop_duplicates()
known = off.merge(handled, on=keys, how="left", indicator=True)._merge.eq("both")
print(f"{len(off)} called off, {known.sum()} of them dealt with before")
off = off[~known.to_numpy()].reset_index(drop=True)
scale = off.body_length * CROP
off["new_x"] = off.x + (off.to_x - off.crop_x) * scale
off["new_y"] = off.y + (off.to_y - off.crop_y) * scale
off["moved"] = ((off.new_x - off.x) ** 2 + (off.new_y - off.y) ** 2) ** 0.5
off["moved"] /= off.body_length
off.to_csv(out / "called_off.csv", index=False)
print(off.groupby(["maker", "use", "keypoint"]).moved.describe().round(2).to_string())

paths = read_dataset(data)[0].set_index("image_id").path
per_sheet = ROWS * COLUMNS
for start in range(0, len(off), per_sheet):
    sheet = Image.new("RGB", (COLUMNS * 2 * SIDE, ROWS * (SIDE + 30)))
    for place, (number, p) in enumerate(off.iloc[start : start + per_sheet].iterrows()):
        side = 1.6 * p.body_length
        crop = Crop(p.x - side / 2, p.y - side / 2, side=side, size=SIDE)
        with Image.open(paths[p.image_id]) as image:
            bare = crop.render(image)
        marked = bare.copy()
        draw = ImageDraw.Draw(marked)
        for spot, colour in (((p.x, p.y), "red"), ((p.new_x, p.new_y), "lime")):
            if pd.notna(spot[0]):
                x, y = crop.from_image([spot])[0]
                draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=colour, width=2)
        left = (place % COLUMNS) * 2 * SIDE
        top = (place // COLUMNS) * (SIDE + 30)
        sheet.paste(bare, (left, top))
        sheet.paste(marked, (left + SIDE, top))
        text = f"{number} {p.keypoint} {p.maker} {p.environment} {p.moved:.2f}\n{p.why}"
        ImageDraw.Draw(sheet).text((left + 4, top + SIDE + 1), text[:120], fill="white")
    sheet.save(out / f"sheet-{start // per_sheet:02d}.png")
