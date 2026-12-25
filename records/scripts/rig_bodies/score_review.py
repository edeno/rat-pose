"""What independent reviewers said of the labels laid out by make_review.py.

usage: score_review.py NAME      (from the repository, PYTHONPATH=src)

Reads runs/rig_bodies/NAME/truth.csv and pack/out/WHONN_verdicts.json. Prints, for each
reviewer, how many of the labels that were wrong on purpose it called off, and how near
the true place it put them; then what the reviewers said of the labels left as they
were, by source, point and rig. Writes NAME/verdicts.csv (one row a label) and draws the
labels that two reviewers call off at the same place (NAME/doubted/, label red, each
reviewer's place green and blue).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from rat_pose.build import read_dataset
from rat_pose.drafting import Crop

SAME = 0.1  # body lengths within which two reviewers' places are one
CROP = 5.0 / 800  # body lengths in a crop pixel (make_review.py)
root = Path("runs/rig_bodies") / sys.argv[1]
truth = pd.read_csv(root / "truth.csv", dtype={"frame": str}, keep_default_na=False)
rows = []
for file in sorted((root / "pack/out").glob("*_verdicts.json")):
    for frame, points in json.loads(file.read_text()).items():
        for keypoint, said in points.items():
            place = {"to_x": said.get("x", np.nan), "to_y": said.get("y", np.nan)}
            row = {"who": file.name[0], "frame": frame, "keypoint": keypoint, **place}
            rows.append(row | {"verdict": said["verdict"], "why": said.get("why", "")})
said = pd.DataFrame(rows)
if said.duplicated(["who", "frame", "keypoint"]).any():
    raise ValueError("a reviewer judged a label twice")
one = truth.merge(said, on=["frame", "keypoint"], how="inner")
if len(one) != len(said):
    raise ValueError(f"{len(said) - len(one)} verdicts are of labels not laid out")
complete = one.groupby(["who", "frame"]).size()
asked = truth.groupby("frame").size().reindex(complete.index.get_level_values(1))
short = complete.index[complete.to_numpy() < asked.to_numpy()]
print("frames without all verdicts:", list(short))
# how far, in body lengths, the reviewer's place lies from the label shown and the label
one["moved_by"] = np.hypot(one.to_x - one.crop_x, one.to_y - one.crop_y) * CROP
shift = (one[["shown_x", "shown_y"]].to_numpy() - one[["x", "y"]].to_numpy()) / (
    one.body_length.to_numpy()[:, None]
)
there = one[["to_x", "to_y"]].to_numpy() - one[["crop_x", "crop_y"]].to_numpy()
one["from_label"] = np.hypot(*(there * CROP + shift).T)
one["off"] = one.verdict == "off"
one["unsure"] = one.verdict == "unsure"
one.to_csv(root / "verdicts.csv", index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)
planted = one[one.planted != ""]
caught = planted.groupby(["planted", "who"]).agg(
    labels=("off", "size"),
    called_off=("off", "mean"),
    unsure=("unsure", "mean"),
    from_label=("from_label", "median"),
)
print("\nWrong on purpose\n", caught.round(2).to_string())

real = one[one.planted == ""].copy()
real["maker"] = np.where(real.source == "people", "people", "agents")
wide = real.pivot(index=["frame", "keypoint"], columns="who", values="off")
who = [w for w in wide if wide[w].notna().any()]
seen = wide[who].dropna().astype(bool)
both = seen.all(axis=1).rename("both")
real = real.merge(both, left_on=["frame", "keypoint"], right_index=True, how="left")
for by in (["use", "maker"], ["maker", "keypoint"], ["source"], ["environment"]):
    table = real.groupby([*by, "who"]).agg(
        labels=("off", "size"), off=("off", "mean"), unsure=("unsure", "mean")
    )
    table = table.unstack("who")
    table["both off"] = real[real.who == who[0]].groupby(by).both.mean()
    print("\nLeft as they were\n", (table * 1).round(2).to_string())

if len(who) == 2:
    pairs = real[real.both.eq(True)]
    a, b = (pairs[pairs.who == w].set_index(["frame", "keypoint"]) for w in who)
    b = b.loc[a.index]
    apart = np.hypot(a.to_x - b.to_x, a.to_y - b.to_y) * CROP
    same = a[apart <= SAME].assign(b_x=b.to_x, b_y=b.to_y, b_why=b.why, apart=apart)
    print(f"\n{len(a)} labels both call off, {len(same)} of them at one place")
    shown = ["environment", "animal", "source", "use", "moved_by", "why", "b_why"]
    print(same[shown].round(2).to_string(max_colwidth=60))
    paths = read_dataset(Path("data-final"))[0].set_index("image_id").path
    (root / "doubted").mkdir(exist_ok=True)
    for (frame, keypoint), p in same.iterrows():
        side = 2.4 * p.body_length
        crop = Crop(p.x - side / 2, p.y - side / 2, side=side, size=700)
        picture = crop.render(Image.open(paths[p.image_id]))
        draw = ImageDraw.Draw(picture)
        per = p.body_length * CROP
        spots = [
            ((p.x, p.y), "red"),
            (
                (p.x + (p.to_x - p.crop_x) * per, p.y + (p.to_y - p.crop_y) * per),
                "lime",
            ),
            ((p.x + (p.b_x - p.crop_x) * per, p.y + (p.b_y - p.crop_y) * per), "cyan"),
        ]
        for spot, colour in spots:
            x, y = crop.from_image([spot])[0]
            draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=colour, width=2)
        draw.text((20, 670), f"{frame} {keypoint} {p.source}", fill="white")
        picture.save(root / "doubted" / f"{frame}-{keypoint}.png")
