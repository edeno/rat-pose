"""Pictures and drafts, with proposed fixes, for labels that break anatomical rules."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from rat_pose.coco import body_lengths, estimate_body_length
from rat_pose.drafting import choose_crop

# each label was given the name that comes one earlier than its own
ONE_OFF = {
    "nose": "earL",
    "earL": "earR",
    "earR": "hindJointL",
    "hindJointL": "hindJointR",
    "hindJointR": "spine1",
    "spine1": "spine2",
}
LED_OFF = {
    "greenLED": "redLED",
    "tailBase": "greenLED",
    "tailMid": "tailBase",
    "tailTip": "tailMid",
    "hoodBase": "tailTip",
}
EARS = {"earL": "earR", "earR": "earL"}
HIPS = {"hindJointL": "hindJointR", "hindJointR": "hindJointL"}
OFF_RAT = {"earL": None, "earR": None, "tailTip": None}
SUSPECT = [
    ("4a6595cc", "ears-and-tail-tip-off-rat", OFF_RAT),
    ("5cf49bbd", "names-one-off", ONE_OFF),
    ("179d4b9a", "ears-swapped", EARS),
    ("46f8979d", "ears-swapped", EARS),
    ("b55db404", "names-one-off", ONE_OFF),
    ("a7d31771", "names-one-off", ONE_OFF),
    ("f7277c49", "names-one-off", ONE_OFF),
    ("9d9cada4", "led-and-tail-names-off", LED_OFF),
    ("e0b6464d", "led-and-tail-names-off", LED_OFF),
    ("4a685266", "hips-swapped", HIPS),
    ("ebd653df", "hips-swapped", HIPS),
    ("c00c1f3a", "not-sure", {}),
    ("8c9e22a4", "not-sure", {}),
]
SHOWN = "greenLED redLED nose earL earR hoodBase spine1 spine2 hindJointL hindJointR"
SHOWN = [*SHOWN.split(), "tailBase", "tailMid", "tailTip"]

folder = Path("runs/checking/names-01")
folder.mkdir()
images = pd.read_parquet("data/images.parquet")
points = pd.read_parquet("data/points.parquet")
lengths = body_lengths(images, points)
points = points[points.state == "placed"]
images = images.set_index("image_id")
rng = np.random.default_rng(0)
key, frames = {}, {}
for n, (start, problem, rename) in enumerate(SUSPECT):
    (image_id,) = images.index[images.index.str.startswith(start)]
    name = f"{n + 1:02}-{problem}"
    mine = points[points.image_id == image_id]
    new = mine.assign(keypoint=mine.keypoint.map(lambda k: rename.get(k, k)))
    new = new.dropna(subset="keypoint").set_index("keypoint")
    if not new.index.is_unique:
        raise ValueError(f"{name}: {new.index[new.index.duplicated()].tolist()}")
    row = images.loc[image_id]
    size = (row.width, row.height)
    length = estimate_body_length(lengths, row.animal, row.environment, size)
    crop = choose_crop(new[["x", "y"]].to_numpy(), length, rng)
    crop.render(Image.open(f"data/images/{image_id}.png")).save(folder / f"{name}.png")
    key[name] = {"image_id": image_id, "keypoint": problem, **asdict(crop)}
    frames[name] = {k: {"state": "hidden"} for k in SHOWN}
    for k in new.index:
        x, y = crop.from_image(new.loc[[k], ["x", "y"]].to_numpy())[0]
        if k in SHOWN and 0 <= x < crop.size and 0 <= y < crop.size:
            frames[name][k] = {"state": "placed", "x": float(x), "y": float(y)}
            frames[name][k]["confidence"] = 1.0
        else:
            print(name, k, "not shown", round(x), round(y))
Path(f"{folder}-key.json").write_text(json.dumps(key, indent=1))
Path(f"{folder}-draft.json").write_text(json.dumps({"frames": frames}, indent=1))
