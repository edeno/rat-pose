"""Apply Claude's changes to the drafts of a batch, made by looking at each picture.

usage: fix_drafts.py NAME

Reads ``fixes/NAME.json``:

recrop
    Frame number to [x, y, scale]: a new picture centred there, in old picture pixels, with
    its side multiplied by scale. Applied first.
left_out
    Frame numbers to drop.
points
    Frame number to {point: [x, y]} in (new) picture pixels, null for hidden, or "drop" for
    a point that cannot be judged and is left without a label.

The models' own drafts are kept as ``NAME-models.json`` and ``NAME-modelkey.json``.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from rat_pose.drafting import Crop

name = sys.argv[1]
fixes = json.loads((Path(__file__).parent / "fixes" / f"{name}.json").read_text())
folder = Path("runs/checking") / name
files = {
    k: folder.with_name(f"{name}-{k}.json")
    for k in ("draft", "key", "models", "modelkey")
}
if files["models"].exists():
    raise SystemExit("these drafts were already changed")
files["models"].write_text(files["draft"].read_text())
files["modelkey"].write_text(files["key"].read_text())
frames, key = (
    json.loads(files["draft"].read_text())["frames"],
    json.loads(files["key"].read_text()),
)
for frame in list(frames):
    number, k, labels = frame[:2], key[frame], frames[frame]
    picture = folder / f"{frame}.png"
    if number in fixes["left_out"]:
        del frames[frame], key[frame]
        picture.unlink()
        Path(f"data/added/{k['image_id']}.png").unlink()
        continue
    if number in fixes["recrop"]:
        old = Crop(k["x"], k["y"], k["side"], k["size"])
        x, y, scale = fixes["recrop"][number]
        centre, side = old.to_image(np.array([[x, y]]))[0], old.side * scale
        new = Crop(*(centre - side / 2), side, k["size"])
        for point, p in list(labels.items()):
            if p["state"] == "placed":
                at = new.from_image(old.to_image(np.array([[p["x"], p["y"]]])))[0]
                if not ((at >= 0) & (at < new.size)).all():
                    del labels[point]
                    k["from"].pop(point)
                    continue
                p["x"], p["y"] = map(float, at)
        k.update(x=float(new.x), y=float(new.y), side=float(new.side))
        new.render(Image.open(f"data/added/{k['image_id']}.png")).save(picture)
    for point, to in fixes["points"].get(number, {}).items():
        k["from"].pop(point, None)
        if to == "drop":
            labels.pop(point, None)
        elif to is None:
            labels[point] = {"state": "hidden", "confidence": 0.5}
        else:
            labels[point] = {
                "state": "placed",
                "x": to[0],
                "y": to[1],
                "confidence": 0.7,
            }
            k["from"][point] = "claude"
    # a point that no model placed may still be visible, so only LEDs count as hidden
    for point in [
        p for p, v in labels.items() if v["state"] == "hidden" and "LED" not in p
    ]:
        del labels[point]
files["draft"].write_text(json.dumps({"frames": frames}, indent=1))
files["key"].write_text(json.dumps(key, indent=1))
