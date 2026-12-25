"""How sure is a pose model of each point in a chosen set of frames, labelled or not?

usage: point_confidence.py POSE[:EPOCH] FINDER[:EPOCH] FRAMES   (PYTHONPATH=src)

FRAMES is a room (up to 600 of its frames, any split), or sleep-box-back or
sleep-box-hips: sleep-box frames whose labels have a back point and no hips, or hips and
no back point. Training frames are included on purpose: the question is what a model
says of points nobody labelled in frames it trained on. Writes
runs/hip_confidence/POSE-EPOCH+FINDER/FRAMES.parquet and prints, for each point, the
share of frames at 0.5 or more.
"""

import sys
from pathlib import Path

import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.keypoints import KEYPOINTS
from rat_pose.predict import run_shared
from rat_pose.scene import scene_images
from rat_pose.train import saved_version

pose_run, _, pose_epoch = sys.argv[1].partition(":")
finder_run, _, finder_epoch = sys.argv[2].partition(":")
frames = sys.argv[3]
pose_epoch, finder_epoch = int(pose_epoch or 30), int(finder_epoch or 10)
data, shared = Path("data-final"), Path("runs/shared")
images, points, _ = read_dataset(data)
placed = points[points.state == "placed"]
has = placed.groupby(["image_id", "keypoint"]).size().unstack(fill_value=0) > 0
has = has.reindex(images.image_id, fill_value=False)
back = has.back.to_numpy()
hips = (has.hindJointL | has.hindJointR).to_numpy()
chosen = {
    "sleep-box-back": (images.environment == "sleep-box") & back & ~hips,
    "sleep-box-hips": (images.environment == "sleep-box") & hips & ~back,
}.get(frames, images.environment == frames)
part = images[chosen & (images.split != "excluded")]
part = part.sample(min(600, len(part)), random_state=0)

out = Path("runs/hip_confidence") / f"{pose_run}-{pose_epoch}+{finder_run}"
out.mkdir(parents=True, exist_ok=True)
if not (out / f"{frames}.parquet").exists():
    config = shared / pose_run / "pose/train/pytorch_config.yaml"
    pose = saved_version(shared / pose_run / "pose", pose_epoch)
    finder = saved_version(shared / finder_run / "detector", finder_epoch)
    made = run_shared(scene_images(part, data), config, pose, finder, "cuda:0")
    made.to_parquet(out / f"{frames}.parquet")
made = pd.read_parquet(out / f"{frames}.parquet")
sure = made.groupby("keypoint").confidence.agg(
    sure=lambda c: (c >= 0.5).mean() * 100, median="median"
)
print(f"{out.name}, {frames}: {made.image_id.nunique()} frames")
print(sure.reindex(KEYPOINTS).round(2).T.to_string())
