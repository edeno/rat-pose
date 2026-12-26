"""Pick frames in which SLEAP's model fails, for agents to label.

usage: pick_failures.py look FRAMES   (SLEAP's environment)
       pick_failures.py pick NAME N   (DeepLabCut's), both from the repository with
       PYTHONPATH=src:records/scripts/rig_bodies, on CUDA_VISIBLE_DEVICES

``look`` runs both seeds of the whole-frame model ``long_pre`` on FRAMES frames in
which people placed both lights, taking rigs, rats and videos in turn. No frame of an
earlier batch, of a rat the models stop on, or kept for scoring is looked at. ``pick``
takes the N worst: a point counts as failed if both seeds miss it, being unsure (under
0.5) or more than a tenth of a body length off, against people's lights and tail base,
and against the hips and tail tip of DeepLabCut's ``next`` where that is sure (0.8). At
most a tenth of N come from one rat and two from one video; WRONG_LIGHTS are then left
out. Writes runs/rig_bodies/NAME.csv for make_batch.py ids=, and runs/sleap/failures.csv
with every frame's failed points.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from split import held_out

from rat_pose.build import read_dataset

LIGHTS = ["greenLED", "redLED_C"]
SIX = [*LIGHTS, "tailBase", "tailTip", "hindJointL", "hindJointR"]
POINT = ["image_id", "keypoint"]
WRONG_LIGHTS = [  # people swapped the colours, or their green is on no light
    "ab59cae6adb4f2ae0564ebda9aa8ca4d",
    "99ece5cb3a0d936704f9807adc588451",
]
SEEDS = ["long_pre", "long_pre_seed1"]
root, out = Path("runs/rig_bodies"), Path("runs/sleap/failures")
images, points, _ = read_dataset(Path("data-next"))
placed = points[points.state == "placed"]


def look(count: int) -> None:
    """Choose the frames and run both seeds on them."""
    import sleap_io as sio

    from rat_pose.sleap.predict import to_table

    lights = placed[placed.keypoint.isin(LIGHTS)].groupby("image_id").keypoint.nunique()
    used = {
        frame["image_id"]
        for file in root.glob("*/key.json")
        for frame in json.loads(file.read_text()).values()
    }
    used |= set(pd.read_csv(root / "full-01/judged.csv").image_id)
    used |= set(pd.read_csv(root / "full-01/held_frames.csv").image_id)
    away = images.split.isin(["excluded", "val", "test_new_animal"]) | held_out(images)
    pool = images[~away & (images.width > 500) & ~images.image_id.isin(used)]
    pool = pool[pool.image_id.isin(lights.index[lights == 2])]
    pool = pool.assign(environment=pool.environment.fillna("none"))
    pool = pool.sample(frac=1, random_state=0)
    for turn, within in {
        "video": ["video"],
        "animal": ["environment", "animal"],
        "environment": ["environment"],
    }.items():
        pool[f"turn_{turn}"] = pool.groupby(within).cumcount()
        pool = pool.sort_values(f"turn_{turn}", kind="stable")
    frames = pool.head(count).reset_index(drop=True)
    out.mkdir(exist_ok=True)
    skeleton, videos, labelled = sio.Skeleton(list(SIX)), [], []
    for _, part in frames.groupby(["width", "height"]):
        video = sio.Video.from_filename(part.path.tolist())
        videos.append(video)
        labelled += [sio.LabeledFrame(video, n, []) for n in range(len(part))]
    slp = out / "frames.slp"
    labels = sio.Labels(labelled, videos=videos, skeletons=[skeleton])
    labels.save(str(slp), embed=False)
    frames.to_parquet(out / "frames.parquet")
    for seed in SEEDS:
        made = out / f"{seed}.slp"
        command = ["sleap-nn", "predict", "-i", str(slp), "-o", str(made)]
        command += ["-m", f"runs/sleap/six_full/models/{seed}"]
        command += ["--peak_threshold", "0.02"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        table = to_table(sio.load_slp(str(made)), frames, seed)
        table.to_parquet(out / f"{seed}.parquet")
    print(frames.groupby("environment").agg({"image_id": "size", "animal": "nunique"}))


def pick(name: str, count: int) -> None:
    """Rank the frames by their failed points and take the worst."""
    from rat_pose.coco import body_lengths, estimate_body_length
    from rat_pose.predict import run_shared
    from rat_pose.scene import scene_images
    from rat_pose.train import saved_version

    frames = pd.read_parquet(out / "frames.parquet")
    file = out / "next.parquet"
    if not file.exists():
        pose = Path("runs/shared/next/pose")
        finder = Path("runs/shared/next_finder/detector")
        parts = saved_version(pose, 30), saved_version(finder, 10)
        seen = scene_images(
            images[images.image_id.isin(frames.image_id)], Path("data-next")
        )
        config = pose / "train/pytorch_config.yaml"
        run_shared(seen.reset_index(drop=True), config, *parts, "cuda:0").to_parquet(
            file
        )
    other = pd.read_parquet(file)
    other = other[other.confidence >= 0.8]
    other = other[other.keypoint.isin(["tailTip", "hindJointL", "hindJointR"])]
    known = placed[placed.keypoint.isin([*LIGHTS, "tailBase"])]
    known = known[known.image_id.isin(frames.image_id)]
    truth = pd.concat([known[[*POINT, "x", "y"]], other[[*POINT, "x", "y"]]])
    lengths = body_lengths(images, points)
    frames["body_length"] = [
        estimate_body_length(lengths, r.animal, r.environment, (r.width, r.height))
        for r in images.set_index("image_id").loc[frames.image_id].itertuples()
    ]
    truth = truth.merge(frames[["image_id", "body_length"]], on="image_id")
    missed = np.ones(len(truth), dtype=bool)
    for seed in SEEDS:
        made = pd.read_parquet(out / f"{seed}.parquet")
        there = made.set_index(POINT)[["x", "y", "confidence"]].reindex(
            pd.MultiIndex.from_frame(truth[POINT])
        )
        apart = np.hypot(there.x.to_numpy() - truth.x, there.y.to_numpy() - truth.y)
        sure = there.confidence.fillna(0).to_numpy() >= 0.5
        missed &= ~(sure & (apart <= 0.1 * truth.body_length))
    truth["missed"] = missed
    print(truth.groupby("keypoint").missed.agg(["size", "mean"]).round(3))
    failed = truth.groupby("image_id").missed.agg(["sum", "size"])
    names = truth[truth.missed].groupby("image_id").keypoint.agg(" ".join)
    table = frames.merge(failed, left_on="image_id", right_index=True)
    table = table.merge(names.rename("which"), left_on="image_id", right_index=True)
    middle = known[known.keypoint.isin(LIGHTS)].groupby("image_id")[["x", "y"]].mean()
    table = table.join(middle, on="image_id").sample(frac=1, random_state=0)
    table = table.sort_values("sum", ascending=False, kind="stable")
    table.to_csv("runs/sleap/failures.csv", index=False)
    chosen = table[table.groupby("video").cumcount() < 2]
    chosen = chosen[chosen.groupby("animal").cumcount() < count // 10].head(count)
    chosen = chosen[~chosen.image_id.isin(WRONG_LIGHTS)]
    chosen[["image_id", "x", "y"]].to_csv(root / f"{name}.csv", index=False)
    print(len(table), "frames with a failed point of", len(frames))
    print(chosen["sum"].value_counts().to_dict(), "failed points a frame")
    print(chosen.groupby("environment").agg({"video": "nunique", "image_id": "size"}))
    print(chosen.groupby("animal").size().to_dict())


if sys.argv[1] == "look":
    look(int(sys.argv[2]))
else:
    pick(sys.argv[2], int(sys.argv[3]))
