"""Make the pictures and drafts for checking five suspect validation labels."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from rat_pose.coco import body_lengths, estimate_body_length
from rat_pose.drafting import choose_crop

SUSPECT = {
    "0dc36dac0a0ed24dd8b273572238a0ef": "greenLED",
    "6bfe245c5f4aeee6d92d5645f0f0c3e3": "greenLED",
    "486a4bd5be31aa8d4960f6c9b02833ed": "greenLED",
    "70fb139518a912d0dc0b9e616b344a20": "earR",
    "5f5819adff310219ce2a4bf2d60bd418": "hindJointR",
}
SHOWN = ["greenLED", "redLED", "earL", "earR", "hindJointL", "hindJointR", "tailBase"]
folder = Path("runs/checking/val-01")
folder.mkdir()
points = pd.read_parquet("data/points.parquet")
lengths = body_lengths(pd.read_parquet("data/images.parquet"), points)
points = points[points.state == "placed"]
images = pd.read_parquet("data/images.parquet").set_index("image_id")
rng = np.random.default_rng(0)
key, frames = {}, {}
for n, (image_id, keypoint) in enumerate(SUSPECT.items()):
    name = f"{n + 1}-{keypoint}"
    image = Image.open(f"data/images/{image_id}.png")
    mine = points[points.image_id == image_id].set_index("keypoint")
    row = images.loc[image_id]
    size = (row.width, row.height)
    length = estimate_body_length(lengths, row.animal, row.environment, size)
    crop = choose_crop(mine[["x", "y"]].to_numpy(), length, rng)
    crop.render(image).save(folder / f"{name}.png")
    key[name] = {"image_id": image_id, "keypoint": keypoint, **asdict(crop)}
    frames[name] = {}
    for shown in SHOWN:
        frames[name][shown] = {"state": "hidden"}
        if shown in mine.index:
            x, y = crop.from_image(mine.loc[[shown], ["x", "y"]].to_numpy())[0]
            size = crop.size
            if 0 <= x < size and 0 <= y < size:
                frames[name][shown] = {
                    "state": "placed",
                    "x": float(x),
                    "y": float(y),
                    "confidence": 1.0,
                }
            else:
                print(name, shown, "label is outside the picture", round(x), round(y))
Path("runs/checking/val-01-key.json").write_text(json.dumps(key, indent=1))
Path("runs/checking/val-01-draft.json").write_text(
    json.dumps({"frames": frames}, indent=1)
)
