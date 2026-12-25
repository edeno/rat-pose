"""Adapt a pose model to a rig with the frames Claude labelled the body in.

usage: adapt_rig.py BASE RIG [SEED]   (from the repository,
       PYTHONPATH=src:records/scripts/rig_bodies, one GPU visible)

BASE is a pose run trained on the standard set without RIG (without_RIG_standard). Its
epoch 30 is continued for 2,000 steps at rate 1e-5 (the settings of adapt_to_animal.py)
on RIG's training-side frames of runs/rig_bodies/std-train-01/labels.csv, with people's
lights and tail base and the added body points, mixed half and half with the frames
BASE was trained on. The finder is not changed. FRAMES=N in the environment uses only N
of the frames, the rats in turn, and adds _nN to the names below. BODY=no trains the
same frames with people's lights and tail base alone, as a control, and adds _nobody.

Writes the model to runs/adapted/BASE_RIG_bodies_sSEED and its predictions for RIG's
held-out rats (rig_bodies/split.py), behind the finder of without_fork-track, to
runs/rig_points/BASE_RIG_bodies_sSEED+without_fork-track/RIG, where body_test.py with
SIDE=held scores them. Prints the lights and tail base usable at confidence 0.5 on the
same frames, for BASE and for the adapted model.
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
from split import HELD_OUT_RATS

from rat_pose.adaptation import adapt_pose, load_adaptation_videos, mix_frames
from rat_pose.build import load_corrections, read_dataset
from rat_pose.coco import body_lengths, to_coco
from rat_pose.predict import run_shared
from rat_pose.report import (
    common_points,
    load_hard_frames,
    score_run,
    scoring_images,
    summarize_at,
    with_checked_leds,
)
from rat_pose.scene import scene_images
from rat_pose.splits import TEST
from rat_pose.train import saved_version
from rat_pose.training_data import (
    add_labels,
    balance,
    hide_lab_blanks,
    select_training,
    standard_points,
)

STEPS, RATE, BASE_SHARE, REPEAT_ADDED, FINDER = (
    2000,
    1e-5,
    0.5,
    10,
    "without_fork-track",
)
TAUGHT = ["greenLED", "redLED_C", "tailBase"]
base_run, rig = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
data, shared = Path("data-final"), Path("runs/shared")
name = f"{base_run}_{rig}_bodies_s{seed}"
images, points, disputed = read_dataset(data)
extra = pd.read_csv("runs/rig_bodies/std-train-01/labels.csv")
of_rig = images[(images.environment == rig) & images.split.isin(TEST)]
with_body, gained = add_labels(of_rig, points, extra)
if os.environ.get("BODY") == "no":
    name += "_nobody"
else:
    points = with_body
new = of_rig[of_rig.image_id.isin(gained)]
if "FRAMES" in os.environ:
    new = new.sample(frac=1, random_state=seed)
    new = new.assign(turn=new.groupby("animal").cumcount()).sort_values("turn")
    new = new.head(int(os.environ["FRAMES"])).drop(columns="turn")
    name += f"_n{len(new)}"
if set(new.animal) & set(HELD_OUT_RATS[rig]):
    raise ValueError("a held-out rat has training-side labels")
known = select_training(images, every_split=True, without_rigs=[rig])
both = pd.concat([known, new])
lengths = body_lengths(both, points)
points = hide_lab_blanks(both, points, disputed, load_corrections())
points = with_checked_leds(points, load_hard_frames()[0]).reset_index(drop=True)
untaught = points.drop(index=standard_points(both, points).index)


def entries(frames: pd.DataFrame) -> dict:
    """These frames as the pose model is trained on them."""
    mine = untaught[untaught.image_id.isin(frames.image_id)]
    return to_coco(
        scene_images(frames, data), points, lengths, tail_room=True, untaught=mine
    )


old = entries(known)
with_scene = scene_images(known, data)
more = dict.fromkeys(with_scene.path[known.project_count.to_numpy() == 0], REPEAT_ADDED)
old = balance(old, dict(zip(with_scene.path, known.animal, strict=True)), more)
mixed = mix_frames(entries(new), old, STEPS, BASE_SHARE, seed=seed)
print(f"{name}: {len(new)} frames of {sorted(new.animal.unique())}")

config = shared / base_run / "pose/train/pytorch_config.yaml"
start = time.time()
pose = adapt_pose(
    Path("runs/adapted", name, "pose"),
    mixed,
    config,
    saved_version(shared / base_run / "pose", 30),
    RATE,
    seed=seed,
)
print(f"trained {(time.time() - start) / 60:.1f} min")

held = scoring_images(images[images.split.isin(TEST)], load_adaptation_videos(), set())
held = held[(held.environment == rig) & held.animal.isin(HELD_OUT_RATS[rig])]
out = Path("runs/rig_points", f"{name}+{FINDER}", rig)
out.mkdir(parents=True)
finder = saved_version(shared / FINDER / "detector", 10)
made = run_shared(scene_images(held, data), config, pose, finder, "cuda:0")
made.to_parquet(out / "predictions.parquet")
for label, folder in (
    ("base", Path("runs/rig_points", f"{base_run}+{FINDER}", rig)),
    ("adapted", out),
):
    scored = score_run(folder, data, held, hide_blanks=True, checked_leds=True)
    scored = common_points(scored)
    scored = scored[scored.keypoint.isin(TAUGHT)]
    at = summarize_at(scored, 0.5, draws=1).set_index("keypoint").usable * 100
    print(label, {k: round(at[k], 1) for k in [*TAUGHT, "all"]}, len(held), "frames")
