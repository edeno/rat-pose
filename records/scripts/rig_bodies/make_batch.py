"""Frames of the three whole-room rigs, cropped for labellers who see no older label.

usage: make_batch.py NAME held|train PER_RIG LABELLERS [SEED] [OPTION=VALUE ...]
       (from the repository, PYTHONPATH=src:records/scripts/rig_bodies)

Options: rigs=RIG,RIG (default all three; RIG:N takes N frames there instead of
PER_RIG); task=FILE beside this script (default
TASK.md); examples=PICTURE (default the pilot's); known=POINT,POINT: only frames where
people placed these points, which are then given to the labeller in known.md, in crop
pixels; a light among them need not be placed if the other light is, for rats that
wear only one; asked=POINT,POINT: the points to label, written into the task with the
known ones; guide=FILE beside this script (default docs/labelling-guide.md);
frames=BATCH: the frames of that earlier batch again, for other labellers, instead of
new ones; need=POINT,POINT: only frames where people placed these, which the labeller
is not told; split=NAME: only frames of that split of the dataset. Only frames of the
rats whose rigs were labelled without hips are taken (split.BACK_SCHEME_RATS), unless
rats=all. ids=CSV: exactly the frames of the dataset in its image_id column, whatever
their side, with the crop around its x, y (pick_hard.py). pictures=CSV: moments of
recordings that are not in the dataset yet (pick_bent.py), instead of frames of it,
saved in runs/rig_bodies/NAME/pictures. With either, held|train and PER_RIG
choose nothing.
raw=yes: also
crops/NNN-raw.png, the crop without brightening, and lights/NNN.png, its middle
enlarged, for lights that brightening washes out.

Takes PER_RIG frames a rig with both lights labelled, from the held-out or the training
side of split.py, spread over rats and videos, leaving out frames of earlier batches.
Each labeller gets runs/rig_bodies/NAME/<letter>/ with crops/NNN.png (five body lengths
wide around the lights, shifted at random), near/NNN.png (the middle of the crop
enlarged, marked in crop pixels), the guide, the task, examples and enlarge.py.
runs/rig_bodies/NAME/key.json says which frame is which.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from split import BACK_SCHEME_RATS, held_out

from rat_pose.build import read_dataset
from rat_pose.coco import body_lengths, estimate_body_length
from rat_pose.drafting import Crop
from rat_pose.sources import read_image

HERE = Path(__file__).parent
WIDE = 5.0  # crop side in body lengths: head to tail tip is about two
NEAR = 210  # half the width of the enlarged middle, in crop pixels (1.3 body lengths)


def grab(moments: pd.DataFrame, folder: Path) -> pd.DataFrame:
    """Save moments of recordings as pictures named by their MD5, one row each."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for file, wanted in moments.sort_values("frame").groupby("file", sort=False):
        film, at = cv2.VideoCapture(file), 0
        for m in wanted.itertuples():
            while (
                at < m.frame
            ):  # a jump into a bare .h264 recording damages the picture
                film.grab()
                at += 1
            ok, frame = film.read()
            at += 1
            if not ok:
                raise ValueError(f"{file}: no frame {m.frame}")
            new = folder / "new.png"
            cv2.imwrite(str(new), frame)
            image_id = hashlib.md5(new.read_bytes()).hexdigest()
            picture = read_image(new.rename(folder / f"{image_id}.png"))
            rows.append({**m._asdict(), **picture, "video": m.recording})
    return pd.DataFrame(rows).set_index("image_id", verify_integrity=True)


name, side, per_rig, labellers = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    int(sys.argv[4]),
)
options = dict(arg.split("=", 1) for arg in sys.argv[5:] if "=" in arg)
seed = int(next((arg for arg in sys.argv[5:] if "=" not in arg), 0))
root = Path("runs/rig_bodies")
RIGS = {  # frames to take in each
    rig: int(count or per_rig)
    for rig, _, count in (
        part.partition(":")
        for part in options.get("rigs", "fork-track,maze,hexmaze").split(",")
    )
}
raw = "raw" in options
KNOWN = [k for k in options.get("known", "").split(",") if k]
images, points, _ = read_dataset(Path("data-final"))
lengths = body_lengths(images, points)
leds = points[points.keypoint.isin(["greenLED", "redLED_C"])]
both = set(leds.groupby("image_id").keypoint.nunique().loc[lambda n: n == 2].index)
used = {
    frame["image_id"]
    for file in root.glob("*/key.json")
    for frame in json.loads(file.read_text()).values()
}
placed = points[points.state == "placed"]
if KNOWN:
    both = set(leds.image_id[leds.state == "placed"])  # one light is enough
for point in KNOWN:
    if "LED" not in point:
        both &= set(placed.image_id[placed.keypoint == point])
if "frames" in options:
    again = json.loads((root / options["frames"] / "key.json").read_text())
    both, used = {frame["image_id"] for frame in again.values()}, set()
pool = images[images.environment.isin(RIGS) & images.image_id.isin(both - used)]
for point in options.get("need", "").split(","):
    if point:  # placed by people, and not told to the labeller
        pool = pool[pool.image_id.isin(placed.image_id[placed.keypoint == point])]
if "split" in options:
    pool = pool[pool.split == options["split"]]
if options.get("rats") != "all":
    pool = pool[pool.animal.isin(BACK_SCHEME_RATS)]
pool = pool[(held_out(pool) == (side == "held")) & (pool.width > 500)]
pool = pool.sample(frac=1, random_state=seed)
chosen = []
for rig, frames in RIGS.items():
    of_rig = pool[pool.environment == rig]
    turn = of_rig.groupby("video").cumcount()  # videos in turn, then rats in turn
    order = of_rig.assign(turn=turn).sort_values("turn", kind="stable")
    order = order.assign(rat_turn=order.groupby("animal").cumcount())
    chosen += list(order.sort_values("rat_turn", kind="stable").image_id[:frames])
if "ids" in options:
    asked_for = pd.read_csv(options["ids"])
    chosen, leds = asked_for.image_id.tolist(), asked_for[["image_id", "x", "y"]]
    if set(chosen) & used:
        raise ValueError(f"{len(set(chosen) & used)} frames are in earlier batches")
table = images.set_index("image_id").loc[chosen]
if "pictures" in options:
    table = grab(pd.read_csv(options["pictures"]), root / name / "pictures")
    leds = table[["x", "y"]].reset_index()
print(
    table.groupby(["environment", "animal"]).agg(
        frames=("video", "size"), videos=("video", "nunique")
    )
)

key = {}
for letter, labeller_seed in zip(
    "abcdefgh"[:labellers], range(seed * 10 + 1, seed * 10 + 9), strict=False
):
    folder = root / name / letter
    for sub in ("crops", "near", "out"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(labeller_seed)
    numbers = rng.permutation(len(table))  # each labeller sees another order
    known = {}
    for number, (image_id, row) in zip(numbers, table.iterrows(), strict=True):
        length = estimate_body_length(
            lengths, row.animal, row.environment, (row.width, row.height)
        )
        length = row.get("body_length", length)  # given for rigs the dataset lacks
        centre = np.nanmean(leds[leds.image_id == image_id][["x", "y"]].to_numpy(), 0)
        middle = centre + rng.uniform(-0.1, 0.1, 2) * WIDE * length
        crop = Crop(*(middle - WIDE * length / 2), side=WIDE * length)
        whole = Image.open(row.path)
        crop.render(whole).save(folder / "crops" / f"{number:03d}.png")
        if raw:
            dark = crop.render(whole, brighten=False)
            dark.save(folder / "crops" / f"{number:03d}-raw.png")
        given = placed[(placed.image_id == image_id) & placed.keypoint.isin(KNOWN)]
        spots = crop.from_image(given[["x", "y"]].to_numpy()).round().astype(int)
        known[number] = ", ".join(
            f"{k} ({x}, {y})" for k, (x, y) in zip(given.keypoint, spots, strict=True)
        )
        key[f"{letter}{number:03d}"] = {
            "image_id": image_id,
            "animal": row.animal,
            "environment": row.environment,
            "body_length": length,
            "x": crop.x,
            "y": crop.y,
            "side": crop.side,
            "size": crop.size,
        }
        if "pictures" in options:
            new = {"path": str(row.path), "recording": row.recording}
            key[f"{letter}{number:03d}"] |= new | {"frame": int(row.frame)}
    guide = HERE / options["guide"] if "guide" in options else "docs/labelling-guide.md"
    shutil.copy(guide, folder / "labelling-guide.md")
    task = (HERE / options.get("task", "TASK.md")).read_text()
    task = task.replace("KNOWN_POINTS", ", ".join(f"`{k}`" for k in KNOWN))
    asked = options.get("asked", "").split(",")
    task = task.replace("ASKED_POINTS", ", ".join(f"`{k}`" for k in asked))
    (folder / "TASK.md").write_text(task)
    shutil.copy(HERE / "enlarge.py", folder / "enlarge.py")
    examples = options.get("examples", root / "pilot/a/examples.png")
    shutil.copy(examples, folder / "examples.png")
    if KNOWN:
        lines = [f"- {n:03d}: {known[n]}" for n in sorted(known)]
        (folder / "known.md").write_text("\n".join(lines) + "\n")
    middle = [str(v) for v in (400 - NEAR, 400 - NEAR, 400 + NEAR, 400 + NEAR)]
    enlarged = {"near": ""} | ({"lights": "-raw"} if raw else {})
    for sub, ending in enlarged.items():
        (folder / sub).mkdir(exist_ok=True)
        for number in numbers:  # as a labeller would do first
            frame = f"{number:03d}{ending}"
            command = [sys.executable, "enlarge.py", frame, *middle, "near"]
            subprocess.run(command, cwd=folder, check=True)
            (folder / "out/near.png").rename(folder / sub / f"{number:03d}.png")
(root / name / "key.json").write_text(json.dumps(key, indent=1))
