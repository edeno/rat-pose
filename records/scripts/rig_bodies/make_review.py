# ruff: noqa: E501
"""Lay out labels for independent reviewers, some of them moved on purpose.

usage: make_review.py NAME TRAIN_FRAMES PER_AGENT [SEED] [OPTION=VALUE...]
       (from the repository, PYTHONPATH=src)

Takes every frame of haunch-01/held_labels.csv and TRAIN_FRAMES of haunch-02's training
frames, the same number from each batch as far as it has them, with every body point of
the guide that trains or scores on them, whoever placed it. In a quarter of the frames
one label is wrong on purpose, so that the reviewers' own eye can be measured: a hip
pair moved forward to the flank, a hip pair swapped, or one point moved by a fifth to a
third of a body length. The reviewers are told that some labels are wrong, not which
ones, how many or who made them.

With batches=, every frame of these batches instead (their agreed points without those of
left_out.csv, and people's), the lights too; TRAIN_FRAMES is then not used, and a pair of
lights may be the one that is swapped. With frames=CSV (image_id, body_length, use),
these frames of the dataset, with people's labels and those of labels=CSV if given
(columns as train_labels.csv). raw=yes leaves the pictures as they were filmed, for
rings of lights that brightening washes out, with TASK-review-rings.md as the task.

Writes runs/rig_bodies/NAME: pack/ (what reviewers see), truth.csv (every label with its
source and the place shown) and assignment-NN.md per run of PER_AGENT frames.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from rat_pose.build import read_dataset
from rat_pose.drafting import Crop
from rat_pose.training_data import until_redefined

HERE = Path(__file__).parent
WIDE = 5.0  # crop side in body lengths
POINTS = "nose earL earR spine1 spine2 spine3 spine4 hindJointL hindJointR".split()
POINTS += ["tailBase", "tailMid", "tailTip"]
HIPS = ["hindJointL", "hindJointR"]
LIGHTS = ["greenLED", "redLED_C"]
FLANK = 0.15  # how far ahead of the haunch people put the hip, about, in body lengths
PYTHON = Path(".venv/bin/python").absolute()
ASSIGNMENT = """You are checking labels on pictures of rats. Work ONLY inside the folder
{pack} . Do not open, list or read anything outside it, and in its out/ subfolder open only
files you made yourself.

1. Read TASK.md and labelling-guide.md in that folder and follow them exactly.
2. Your frames are {frames}. Check all of them and only those.
3. The only program you may run is the provided one, from inside that folder:
   cd {pack} && {python} enlarge.py NNN X0 Y0 X1 Y1 NAME [BRIGHTER] [POINT:X:Y ...]
   Start every NAME with WHO{part}_ , where WHO is the letter you were given. Write no scripts.
   Use at most about three enlargements a frame.
4. Write your verdicts with the Write tool to {pack}/out/WHO{part}_verdicts.json in the format
   TASK.md shows, frame numbers as three-digit strings.

When done, reply with one line: the file you wrote, how many labels you called ok, off and
unsure, and the exact model name or id you are running as ("unknown" if you do not know it).
"""

options = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
given = [arg for arg in sys.argv[1:] if "=" not in arg]
name, wanted, per_agent = given[0], int(given[1]), int(given[2])
seed = int(given[3]) if len(given) > 3 else 0
raw = "raw" in options
rng = np.random.default_rng(seed)
root = Path("runs/rig_bodies")
out, pack = root / name, (root / name / "pack").resolve()
for sub in ("crops", "plain", "marked", "out"):
    (pack / sub).mkdir(parents=True)

images, points, _ = read_dataset(Path("data-final"))
images = images.set_index("image_id")
if "batches" in options:
    POINTS = [*LIGHTS, *(k for k in POINTS if k not in ("spine3", "spine4"))]
    wrong = pd.read_csv(HERE / "left_out.csv")[["image_id", "keypoint"]]
    wrong = pd.MultiIndex.from_frame(wrong)
    parts, keys = [], []
    for batch in options["batches"].split(","):
        part = pd.read_csv(root / batch / "agreed.csv").assign(batch=batch)
        use = "scoring" if "score" in batch else "training"
        parts.append(part.assign(use=use))
        key = json.loads((root / batch / "key.json").read_text()).values()
        keys.append(pd.DataFrame(key).drop_duplicates("image_id"))
    ours = pd.concat(parts, ignore_index=True)
    bad = pd.MultiIndex.from_frame(ours[["image_id", "keypoint"]]).isin(wrong)
    ours = ours[~bad].drop_duplicates(["image_id", "keypoint"])
    keys = pd.concat(keys).drop_duplicates("image_id").set_index("image_id")
    known = images.path.reindex(keys.index)
    keys["path"] = keys["path"].fillna(known) if "path" in keys else known
    images = keys[["path", "animal", "environment"]]
    chosen = list(ours.image_id.unique())
elif "frames" in options:
    POINTS = [*LIGHTS, *(k for k in POINTS if k not in ("spine3", "spine4"))]
    listed = pd.read_csv(options["frames"])
    chosen = listed.image_id.tolist()
    ours = pd.DataFrame(columns=["image_id", "keypoint", "x", "y", "batch"])
    if "labels" in options:
        ours = pd.read_csv(options["labels"])
        ours = ours[ours.image_id.isin(chosen)].drop(columns="body_length")
    ours = ours.merge(listed, on="image_id")
else:
    held = pd.read_csv(root / "haunch-01/held_labels.csv").assign(use="scoring")
    train = pd.read_csv(root / "haunch-02/train_labels.csv").assign(use="training")
    frames = train.groupby("image_id").batch.first().sample(frac=1, random_state=seed)
    turn = frames.groupby(frames).cumcount().sort_values(kind="stable")
    chosen = [*held.image_id.unique(), *turn.index[:wanted]]
    ours = pd.concat([held, train])
ours = ours.assign(source=ours.batch)
people = until_redefined(points)
people = people[people.state == "placed"].assign(source="people")
labels = pd.concat([people, ours])  # people first: their label is the one that is used
labels = labels[labels.image_id.isin(chosen) & labels.keypoint.isin(POINTS)]
labels = labels.drop_duplicates(["image_id", "keypoint"])
about = listed if "frames" in options else ours
length = about.groupby("image_id").body_length.first()
use = about.groupby("image_id").use.first()

order = rng.permutation(chosen)
altered = set(rng.choice(order, len(order) // 4, replace=False))
rows, listing = [], []
for number, image_id in enumerate(order):
    frame = f"{number:03d}"
    size, row = length[image_id], images.loc[image_id]
    part = labels[labels.image_id == image_id].set_index("keypoint")
    part = part.reindex([p for p in POINTS if p in part.index])
    true = part[["x", "y"]].to_numpy(float)
    shown, planted = true.copy(), {}
    if image_id in altered:
        hips = [part.index.get_loc(h) for h in HIPS if h in part.index]
        leds = [part.index.get_loc(k) for k in LIGHTS if k in part.index]
        ways = ["moved"] + ["lights swapped"] * (len(leds) == 2)
        if len(hips) == 2:
            ways += ["swapped"]
            if "tailBase" in part.index:
                ways += ["flank"]
        way = rng.choice(ways)
        if way == "swapped":
            shown[hips] = true[hips[::-1]]
        elif way == "lights swapped":
            hips = leds
            shown[hips] = true[hips[::-1]]
        elif way == "flank":
            ahead = true[hips].mean(0) - true[part.index.get_loc("tailBase")]
            shown[hips] += FLANK * size * ahead / np.linalg.norm(ahead)
        else:
            hips = [rng.integers(len(part))]
            angle, step = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 0.33)
            shown[hips] += step * size * np.array([np.cos(angle), np.sin(angle)])
        planted = dict.fromkeys(part.index[hips], way)
    middle = np.nanmean(true, 0) + rng.uniform(-0.1, 0.1, 2) * WIDE * size
    crop = Crop(*(middle - WIDE * size / 2), side=WIDE * size)
    crop.render(Image.open(row.path), brighten=not raw).save(
        pack / "crops" / f"{frame}.png"
    )
    at = crop.from_image(shown)
    low = np.clip(at.min(0) - 90, 0, 799).astype(int)
    high = np.clip(at.max(0) + 90, low + 1, 800).astype(int)
    marks = [f"{k}:{x:.0f}:{y:.0f}" for k, (x, y) in zip(part.index, at, strict=True)]
    box = [str(v) for v in (*low, *high)]
    for kind, given in (("plain", []), ("marked", marks)):
        # run from the pack: enlarge.py reads crops/ and writes out/
        command = [str(PYTHON), str((HERE / "enlarge.py").resolve()), frame, *box, kind]
        subprocess.run([*command, *given], cwd=pack, check=True)
        (pack / "out" / f"{kind}.png").rename(pack / kind / f"{frame}.png")
    tenth = 0.1 * 800 / WIDE
    listing.append(f"- {frame} (a tenth is {tenth:.0f}): " + ", ".join(marks))
    for k, xy, spot, to in zip(part.index, true, at, shown, strict=True):
        rows.append(
            {
                "frame": frame,
                "keypoint": k,
                "image_id": image_id,
                "environment": row.environment,
                "animal": row.animal,
                "use": use[image_id],
                "source": part.source[k],
                "planted": planted.get(k, ""),
                "x": xy[0],
                "y": xy[1],
                "shown_x": to[0],
                "shown_y": to[1],
                "crop_x": spot[0],
                "crop_y": spot[1],
                "body_length": size,
            }
        )
truth = pd.DataFrame(rows)
truth.to_csv(out / "truth.csv", index=False)
(pack / "labels.md").write_text("\n".join(listing) + "\n")
task = "TASK-review-rings.md" if raw else "TASK-review.md"
(pack / "TASK.md").write_text((HERE / task).read_text())
guide = (HERE / "GUIDE-anatomy.md").read_text()
lines = Path("docs/labelling-guide.md").read_text().splitlines()
lights = [line for line in lines if line.startswith(("| `greenLED`", "| `redLED_C`"))]
rows_start = "| --- | --- |\n"
guide = guide.replace(rows_start, rows_start + "\n".join(lights) + "\n", 1)
(pack / "labelling-guide.md").write_text(guide)
(pack / "enlarge.py").write_text((HERE / "enlarge.py").read_text())
numbers = [f"{n:03d}" for n in range(len(order))]
for n, start in enumerate(range(0, len(numbers), per_agent)):
    text = ASSIGNMENT.format(
        pack=pack,
        frames=", ".join(numbers[start : start + per_agent]),
        python=PYTHON,
        part=f"{n:02d}",
    )
    (pack / f"assignment-{n:02d}.md").write_text(text)
print(truth.groupby(["use", "source"]).frame.agg(["size", "nunique"]))
print(truth.groupby("planted").frame.agg(["size", "nunique"]))
print(truth.keypoint.value_counts().to_dict(), len(order), "frames")
