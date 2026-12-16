"""Claude's changes to the drafts of batch rear-01, made by looking at each picture.

Positions are in picture pixels. None: hidden in the scene. DROP: cannot be judged, so the
point is left without a label.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from rat_pose.drafting import Crop

DROP = "drop"
WIDER = {"04": (466.8, 69.2, 483.4), "20": (136.8, -77.6, 529.0)}
LEFT_OUT = {"17"}  # no rat can be made out
FIX = {
    "01": {"tailBase": (262, 278), "tailMid": (150, 262), "tailTip": (72, 215)},
    "02": {"tailBase": (482, 292), "tailMid": (545, 372)},
    "03": {"tailMid": (345, 395), "tailTip": (303, 338)},
    "04": {
        "tailBase": (415, 428),
        "tailMid": (345, 425),
        "tailTip": (276, 414),
        "hindJointL": DROP,
        "hindJointR": DROP,
    },
    "05": {"tailMid": (432, 650), "tailTip": (440, 765)},
    "06": {
        "tailBase": (205, 392),
        "hindJointL": (235, 335),
        "hindJointR": (258, 452),
        "earL": DROP,
        "nose": (388, 495),
        "tailMid": DROP,
        "tailTip": DROP,
    },
    "07": {"tailMid": DROP, "tailTip": DROP},
    "08": {"tailBase": (497, 445), "tailMid": (487, 570), "tailTip": (398, 684)},
    "09": {"tailBase": (745, 545), "tailMid": DROP, "tailTip": DROP},
    "10": {"tailBase": (497, 500), "tailMid": (495, 630), "tailTip": (500, 745)},
    "11": {
        "tailBase": (465, 545),
        "tailMid": (640, 600),
        "tailTip": (682, 690),
        "earL": None,
        "earR": None,
    },
    "12": {"tailBase": (428, 300), "hindJointR": (408, 375), "hindJointL": (495, 380)},
    "13": {
        "tailBase": (362, 262),
        "tailMid": (240, 258),
        "tailTip": (120, 274),
        "hindJointL": (400, 240),
        "hindJointR": (372, 326),
    },
    "14": {"tailBase": (447, 395)},
    "15": {
        "tailBase": (600, 420),
        "tailMid": (672, 485),
        "tailTip": (702, 572),
        "hindJointL": DROP,
        "hindJointR": DROP,
    },
    "18": {
        "tailBase": DROP,
        "tailMid": DROP,
        "tailTip": DROP,
        "hindJointL": DROP,
        "hindJointR": DROP,
    },
    "19": {"tailBase": (477, 445), "tailTip": (473, 622)},
    "20": {"tailBase": (500, 395), "tailMid": (513, 465), "tailTip": (509, 541)},
}
folder = Path("runs/checking/rear-01")
draft_file, key_file = (folder.with_name(f"rear-01-{k}.json") for k in ("draft", "key"))
frames, key = (
    json.loads(draft_file.read_text())["frames"],
    json.loads(key_file.read_text()),
)
folder.with_name("rear-01-models.json").write_text(draft_file.read_text())
for name in list(frames):
    number, k = name[:2], key[name]
    if number in LEFT_OUT:
        del frames[name], key[name]
        (folder / f"{name}.png").unlink()
        Path(f"data/added/{k['image_id']}.png").unlink()
        continue
    if number in WIDER:
        old = Crop(k["x"], k["y"], k["side"], k["size"])
        new = Crop(*WIDER[number])
        for p in frames[name].values():
            if p["state"] == "placed":
                xy = new.from_image(old.to_image(np.array([[p["x"], p["y"]]])))[0]
                p["x"], p["y"] = map(float, xy)
        k.update(x=new.x, y=new.y, side=new.side)
        image = Image.open(f"data/added/{k['image_id']}.png")
        new.render(image).save(folder / f"{name}.png")
    for point, to in FIX.get(number, {}).items():
        if to == DROP:
            frames[name].pop(point, None)
            k["from"].pop(point, None)
        elif to is None:
            frames[name][point] = {"state": "hidden", "confidence": 0.5}
            k["from"].pop(point, None)
        else:
            frames[name][point] = {
                "state": "placed",
                "x": to[0],
                "y": to[1],
                "confidence": 0.7,
            }
            k["from"][point] = "claude"
for labels in frames.values():
    # a point that no model placed may still be visible, so only LEDs count as hidden
    for point in [
        p for p, v in labels.items() if v["state"] == "hidden" and "LED" not in p
    ]:
        del labels[point]
draft_file.write_text(json.dumps({"frames": frames}, indent=1))
key_file.write_text(json.dumps(key, indent=1))
