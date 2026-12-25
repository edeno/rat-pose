"""Where SuperAnimal-TopViewMouse, as given out, puts its points on our rats.

usage: superanimal_places.py   (from the repository, PYTHONPATH=src, one GPU visible)

SuperAnimal's pose model with its own 27 points, not trained by us, behind the released
rat finder, on 400 frames where people placed both hips, spine1, the tail base and a
light, and on the fork-track and maze frames where Claude added body points. Writes the
predictions to runs/superanimal_places/predictions.parquet. Prints, by group of rigs,
each SuperAnimal point's median confidence and its place along the line from the lights
to people's tail base (0 to 1) and across it, beside the places of our labels.
"""

from pathlib import Path

import deeplabcut.pose_estimation_pytorch as dlc
import numpy as np
import pandas as pd
from deeplabcut.pose_estimation_pytorch.config import PoseConfig
from deeplabcut.pose_estimation_pytorch.modelzoo.utils import (
    get_super_animal_snapshot_path,
)

from rat_pose.build import read_dataset
from rat_pose.predict import open_runners, to_table
from rat_pose.train import DETECTOR_NET, POSE_NET, SUPERANIMAL, saved_version

OURS = ["nose", "earL", "earR", "spine1", "spine2", "hindJointL", "hindJointR"]
NEED = ["hindJointL", "hindJointR", "spine1", "tailBase"]
out = Path("runs/superanimal_places")
out.mkdir(parents=True, exist_ok=True)
images, points, _ = read_dataset(Path("data-final"))
placed = points[points.state == "placed"]
added = pd.concat(
    pd.read_csv(file)
    for file in sorted(Path("runs/rig_bodies").glob("std-*/labels.csv"))
)
added = added[added.state == "placed"]
has = placed[placed.keypoint.isin(NEED)].groupby("image_id").keypoint.nunique()
people = images[images.image_id.isin(has.index[has == len(NEED)])]
people = people[people.split.isin(["train", "val"])].sample(400, random_state=0)
chosen = pd.concat([people, images[images.image_id.isin(added.image_id)]])

if not (out / "predictions.parquet").exists():
    shared = Path("runs/shared/release")
    ours = shared / "pose/train/pytorch_config.yaml"
    _, finder, _ = open_runners(
        ours,
        saved_version(shared / "pose", 30),
        saved_version(shared / "detector", 10),
        "cuda:0",
        batch_size=1,
        boxes=1,
    )
    settings = PoseConfig.build_for_superanimal_inference(
        super_animal=SUPERANIMAL,
        model_name=POSE_NET,
        detector_name=DETECTOR_NET,
        max_individuals=1,
    )
    pose = dlc.get_pose_inference_runner(
        model_config=settings,
        snapshot_path=get_super_animal_snapshot_path(SUPERANIMAL, POSE_NET),
        max_individuals=1,
        device="cuda:0",
        batch_size=1,
    )
    files = chosen.path.tolist()
    found = pose.inference(
        list(zip(files, finder.inference(images=files), strict=True))
    )
    paths = dict(zip(chosen.path, chosen.image_id, strict=True))
    table = to_table(
        dict(zip(files, found, strict=True)),
        paths,
        list(settings["metadata"]["bodyparts"]),
        "sa",
    )
    table.to_parquet(out / "predictions.parquet")
made = pd.read_parquet(out / "predictions.parquet")

known = placed.pivot_table(index="image_id", columns="keypoint", values=["x", "y"])


def place(table: pd.DataFrame) -> pd.DataFrame:
    """Each row's place along and across the line from the lights to the tail base."""
    k = known.loc[table.image_id]
    leds = np.stack([np.c_[k["x"][c], k["y"][c]] for c in ("greenLED", "redLED_C")])
    led = np.nanmean(leds, axis=0)
    axis = np.c_[k["x"]["tailBase"], k["y"]["tailBase"]] - led
    length = np.linalg.norm(axis, axis=1)
    unit = axis / length[:, None]
    d = table[["x", "y"]].to_numpy() - led
    along = (d * unit).sum(1) / length
    across = (-d[:, 0] * unit[:, 1] + d[:, 1] * unit[:, 0]) / length
    return table.assign(along=along, across=across)


rig = chosen.set_index("image_id").environment
group = rig.where(rig.isin(["fork-track", "maze"]), "rigs with people's hips")
labels = pd.concat(
    [placed[placed.keypoint.isin(OURS)], added[added.keypoint.isin(OURS)]]
)
labels = labels[labels.image_id.isin(chosen.image_id)]
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
for name, table in (("SuperAnimal", made), ("our labels", labels)):
    table = place(table[table.image_id.isin(known.index)])
    table = table.assign(group=table.image_id.map(group))
    if "confidence" not in table:
        table["confidence"] = np.nan
    wide = table.groupby(["keypoint", "group"]).agg(
        n=("along", "count"),
        along=("along", "median"),
        across=("across", "median"),
        along_spread=("along", lambda v: v.quantile(0.84) - v.quantile(0.16)),
        across_spread=("across", lambda v: v.quantile(0.84) - v.quantile(0.16)),
        confidence=("confidence", "median"),
    )
    print(name)
    print(wide.round(2).unstack("group").to_string())
