"""Twenty held-out frames of the three whole-room rigs, cropped twice for two labellers.

usage: make_pilot.py   (from the repository, PYTHONPATH=src:records/scripts/rig_bodies)

Can hips and tail tips be placed on rats about 100 pixels long? Each frame goes to two
labellers who see neither each other's points nor any older label. Crops are centred on
the labelled LEDs with a random shift, wide enough for a straight tail, so the crop does
not show where the tail base was labelled. Writes runs/rig_bodies/pilot/{a,b}/ (what a
labeller sees) and runs/rig_bodies/pilot/key.json.
"""

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from split import POINTS, held_out

from rat_pose.build import read_dataset
from rat_pose.coco import body_lengths, estimate_body_length
from rat_pose.drafting import Crop

HERE = Path(__file__).parent
PER_RIG = {"fork-track": 7, "maze": 7, "hexmaze": 6}
WIDE = 5.0  # crop side in body lengths: head to tail tip is about two

images, points, _ = read_dataset(Path("data-final"))
lengths = body_lengths(images, points)


def length(row) -> float:
    return estimate_body_length(
        lengths, row.animal, row.environment, (row.width, row.height)
    )


def crop_around(
    row, centre: np.ndarray, rng: np.random.Generator, size: int = 800
) -> Crop:
    side = WIDE * length(row)
    middle = centre + rng.uniform(-0.1, 0.1, 2) * side
    return Crop(*(middle - side / 2), side=side, size=size)


leds = points[points.keypoint.isin(["greenLED", "redLED_C"])]
both = leds.groupby("image_id").keypoint.nunique().eq(2)
pool = images[held_out(images) & images.image_id.map(both).fillna(False)]
pool = pool[pool.width > 500]  # not the narrow view of one maze camera
pool = pool.sample(frac=1, random_state=0)
chosen = []
for rig, n in PER_RIG.items():
    of_rig = pool[pool.environment == rig]
    # one frame a video, taking rats in turn
    first = of_rig.drop_duplicates("video")
    order = first.assign(turn=first.groupby("animal").cumcount()).sort_values(
        ["turn", "animal"]
    )
    chosen += list(order.image_id[:n])
table = images.set_index("image_id").loc[chosen]
print(table.groupby(["environment", "animal"]).size().to_string())

out = Path("runs/rig_bodies/pilot")
key = {}
for who, seed in (("a", 1), ("b", 2)):
    folder = out / who
    (folder / "crops").mkdir(parents=True, exist_ok=True)
    (folder / "out").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    names = rng.permutation(len(chosen))  # each labeller sees another order
    for name, (image_id, row) in zip(names, table.iterrows(), strict=True):
        centre = leds[leds.image_id == image_id][["x", "y"]].to_numpy().mean(0)
        crop = crop_around(row, centre, rng)
        crop.render(Image.open(row.path)).save(folder / "crops" / f"{name:03d}.png")
        key[f"{who}{name:03d}"] = {
            "image_id": image_id,
            "animal": row.animal,
            "environment": row.environment,
            "body_length": length(row),
            "x": crop.x,
            "y": crop.y,
            "side": crop.side,
            "size": crop.size,
        }
    shutil.copy("docs/labelling-guide.md", folder / "labelling-guide.md")
    shutil.copy(HERE / "TASK.md", folder / "TASK.md")
(out / "key.json").write_text(json.dumps(key, indent=1))

# examples: people's labels of the six points on training frames of other rigs
has = (
    points[points.keypoint.isin(POINTS)]
    .groupby("image_id")
    .keypoint.nunique()
    .eq(len(POINTS))
)
train = images[(images.split == "train") & images.image_id.map(has).fillna(False)]
train = train[train.project_count > 0].sample(frac=1, random_state=3)
examples = train.drop_duplicates("environment").head(8)
colours = dict(
    zip(
        POINTS,
        ["#40ff40", "#ff4040", "#ffff40", "#ff40ff", "#40a0ff", "#ffa040"],
        strict=True,
    )
)
width = 620
sheet = Image.new("RGB", (4 * width, 2 * width))
rng = np.random.default_rng(5)
for j, row in enumerate(examples.itertuples()):
    labelled = points[(points.image_id == row.image_id) & points.keypoint.isin(POINTS)]
    centre = labelled[labelled.keypoint.isin(POINTS[:2])][["x", "y"]].to_numpy().mean(0)
    crop = crop_around(row, centre, rng, width - 4)
    picture = crop.render(Image.open(row.path))
    draw = ImageDraw.Draw(picture)
    for name, (x, y) in zip(
        labelled.keypoint, crop.from_image(labelled[["x", "y"]].to_numpy()), strict=True
    ):
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], outline=colours[name], width=2)
        draw.text((x + 6, y - 5), name, fill=colours[name])
    draw.text((40, 20), str(row.environment), fill="white")
    sheet.paste(picture, ((j % 4) * width, (j // 4) * width))
for who in "ab":
    sheet.save(out / who / "examples.png")
print(examples[["environment", "animal"]].to_string())
