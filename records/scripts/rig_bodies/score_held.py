"""Score models against the batches that are labelled for scoring only.

usage: score_held.py [final] POSE-with-FINDER|WHOLE ...
       (from the repository, PYTHONPATH=src)

WHOLE is a run of a model that looks at the whole image and has no finder.

A label is a point that two labellers placed within a tenth of a body length of each
other (agreed.csv), and for the lights of body-score, which nobody labelled again, the
lab's. Labels that a review called off (left_out.csv, label_corrections.csv) are left
out. A point is usable within a tenth of a body length of the label at confidence 0.5
or more. Batches from recordings are read from runs/tracks/POSE-with-FINDER or
runs/tracks/WHOLE (check_videos.sh, check_whole.sh) and are skipped while their track is
missing; those from the dataset are predicted here (on CUDA_VISIBLE_DEVICES) and kept in
runs/score_held. So are the labelled pictures of recordings that a whole-image model has
not tracked: it needs nothing but the picture. With final, the batches of the final test
(final-*) are scored instead, one recording at a time, into runs/score_held/final.csv.

Prints usable of all labels, by batch and point, and writes runs/score_held/scores.csv.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.build import load_corrections, read_dataset
from rat_pose.predict import run_shared, run_whole
from rat_pose.scene import scene_images
from rat_pose.train import saved_version

FROM_TRACKS = ["rs67-score", "sc60-score", "bent-score", "spoke-score", "fan-score"]
FROM_DATASET = ["body-score-01", "body-score-02"]
FINAL = ["final-body", "final-rings", "final-rings-2"]
ONE_WHITE_LIGHT = ["20230518_SC18_04_r2"]  # red and green cannot be told apart
LIGHTS, HIPS = ["greenLED", "redLED_C"], ["hindJointL", "hindJointR"]
NEAR, SURE = 0.1, 0.5
GROUP = dict.fromkeys(LIGHTS, "lights") | dict.fromkeys(HIPS, "hips")
ORDER = ["lights", "nose", "earL", "earR", "spine1", "spine2", "hips"]
ORDER += ["tailBase", "tailMid", "tailTip"]
WHAT = ["image_id", "keypoint", "x", "y", "confidence"]

root, data, out = Path("runs/rig_bodies"), Path("data-final"), Path("runs/score_held")
images, points, _ = read_dataset(data)
called_off = [pd.read_csv(Path(__file__).parent / "left_out.csv"), load_corrections()]
called_off = pd.concat([table[["image_id", "keypoint"]] for table in called_off])
called_off = pd.MultiIndex.from_frame(called_off)


def held_labels(batch: str) -> pd.DataFrame:
    """The labels of a batch, with the body length and where each frame is from."""
    key = pd.DataFrame(json.loads((root / batch / "key.json").read_text()).values())
    key = key.drop_duplicates("image_id").set_index("image_id")
    labels = pd.read_csv(root / batch / "agreed.csv")
    labels = labels[labels.state == "placed"][["image_id", "keypoint", "x", "y"]]
    if batch in FROM_DATASET:
        lab = points[points.image_id.isin(key.index) & points.keypoint.isin(LIGHTS)]
        lab = lab[lab.state == "placed"][["image_id", "keypoint", "x", "y"]]
        labels = pd.concat([lab, labels]).drop_duplicates(["image_id", "keypoint"])
    keep = ~pd.MultiIndex.from_frame(labels[["image_id", "keypoint"]]).isin(called_off)
    facts = [c for c in ("body_length", "recording", "frame", "path") if c in key]
    labels = labels[keep & labels.keypoint.isin(ORDER + [*GROUP])]
    labels = labels.join(key[facts], on="image_id")
    if batch in FINAL:
        white = labels.recording.isin(ONE_WHITE_LIGHT) & labels.keypoint.isin(LIGHTS)
        labels = labels[~white]
    return labels


def predictions(folder: str, batch: str, labels: pd.DataFrame) -> pd.DataFrame | None:
    """The model's points in the frames of a batch, or None without a track."""
    recording = labels.recording.iloc[0] if "recording" in labels else None
    whole = "-with-" not in folder
    track = Path("runs/tracks") / folder / f"{recording}.parquet"
    if recording and not whole and not track.exists():
        return None
    if recording and track.exists():
        frames = labels.drop_duplicates("frame").set_index("frame").image_id
        track = pd.read_parquet(track)[WHAT]
        track = track[track.image_id.isin(frames.index)]
        return track.assign(image_id=track.image_id.map(frames))
    file = out / folder / f"{batch}.parquet"
    if not file.exists():
        pose_run, _, finder_run = folder.partition("-with-")
        runs = Path("runs/shared")
        part = runs / pose_run / ("pose" if finder_run else "whole")
        config, pose = part / "train/pytorch_config.yaml", saved_version(part, 30)
        frames = images[images.image_id.isin(labels.image_id)]
        if recording:
            frames = labels.drop_duplicates("image_id")[["image_id", "path"]]
        file.parent.mkdir(parents=True, exist_ok=True)
        if finder_run:
            finder = saved_version(runs / finder_run / "detector", 10)
            with_scene = scene_images(frames, data)
            made = run_shared(with_scene, config, pose, finder, "cuda:0")
        else:
            made = run_whole(frames, config, pose, "cuda:0")
        made.to_parquet(file)
    return pd.read_parquet(file)[WHAT]


folders = [arg for arg in sys.argv[1:] if arg != "final"]
if final := len(folders) < len(sys.argv) - 1:
    batches = {}
    for batch in FINAL:
        batches |= dict(list(held_labels(batch).groupby("recording")))
else:
    batches = {batch: held_labels(batch) for batch in FROM_TRACKS + FROM_DATASET}
rows = []
for batch, labels in batches.items():
    for folder in folders:
        made = predictions(folder, batch, labels)
        if made is None:
            print(f"{batch}: no track yet of {folder}")
            continue
        both = labels.merge(
            made,
            on=["image_id", "keypoint"],
            how="left",
            suffixes=("", "_model"),
            validate="one_to_one",
            indicator="there",
        )
        # A frame where the finder saw no rat has rows without a place: not usable.
        if (both.there != "both").any():
            raise ValueError(f"{folder}, {batch}: labels without a prediction")
        apart = np.hypot(both.x - both.x_model, both.y - both.y_model)
        apart = apart / both.body_length
        sure = both.confidence >= SURE
        both = both.assign(
            usable=sure & (apart <= NEAR), far=sure & (apart > 0.3), apart=apart
        )
        both["point"] = both.keypoint.replace(GROUP)
        scores = both.groupby("point").agg(
            labels=("usable", "size"),
            usable=("usable", "sum"),
            far=("far", "sum"),
            median_apart=("apart", "median"),
        )
        rows.append(scores.reset_index().assign(batch=batch, run=folder))
table = pd.concat(rows)
out.mkdir(exist_ok=True)
table.to_csv(out / ("final.csv" if final else "scores.csv"), index=False)
table["score"] = table.usable.astype(str) + "/" + table.labels.astype(str)
wide = table.pivot(index=["batch", "run"], columns="point", values="score")
pd.set_option("display.width", 250)
print(wide[[p for p in ORDER if p in wide]].fillna("").to_string())
