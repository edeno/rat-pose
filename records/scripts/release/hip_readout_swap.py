"""Did the hip output layer move during training, or the features under it?

usage: hip_readout_swap.py POSE_RUN FRAMES   (PYTHONPATH=src)

The pose head is one 1x1 convolution from 32 shared features to a heatmap for each
point. This puts the rows of the two hips (heatmap and offsets) of epoch 6 into the
epoch-30 model, and the reverse, and predicts FRAMES as point_confidence.py chose them
(runs/hip_confidence/POSE_RUN-30+release/FRAMES.parquet must exist) behind the released
finder. If the hips come back with the epoch-6 rows, the output layer moved; if they
stay low, the features did. Prints how the rows changed and, for each variant, the share
of frames with each hip at 0.5 or more and the median; writes the predictions to
runs/hip_confidence/swap/.
"""

import sys
from pathlib import Path

import pandas as pd
import torch

from rat_pose.build import read_dataset
from rat_pose.keypoints import KEYPOINTS
from rat_pose.predict import run_shared
from rat_pose.scene import scene_images
from rat_pose.train import saved_version

run, frames = sys.argv[1], sys.argv[2]
shared, out = Path("runs/shared"), Path("runs/hip_confidence/swap")
out.mkdir(parents=True, exist_ok=True)
hips = [KEYPOINTS.index(k) for k in ("hindJointL", "hindJointR")]
offsets = [2 * i + j for i in hips for j in (0, 1)]
rows = {"heatmap_head": hips, "locref_head": offsets}
saved = {
    e: torch.load(saved_version(shared / run / "pose", e), weights_only=False)
    for e in (6, 30)
}

weight = {
    e: saved[e]["model"]["heads.bodypart.heatmap_head.final_conv.weight"] for e in saved
}
bias = {
    e: saved[e]["model"]["heads.bodypart.heatmap_head.final_conv.bias"] for e in saved
}
turn = torch.nn.functional.cosine_similarity(
    weight[6].flatten(1), weight[30].flatten(1)
)
change = pd.DataFrame(
    {
        "same_direction": turn.cpu().numpy(),
        "length_6": weight[6].flatten(1).norm(dim=1).cpu().numpy(),
        "length_30": weight[30].flatten(1).norm(dim=1).cpu().numpy(),
        "bias_6": bias[6].cpu().numpy(),
        "bias_30": bias[30].cpu().numpy(),
    },
    index=KEYPOINTS,
)
print(change.round(3).to_string())

data = Path("data-final")
images = read_dataset(data)[0]
chosen = pd.read_parquet(f"runs/hip_confidence/{run}-30+release/{frames}.parquet")
part = scene_images(images[images.image_id.isin(chosen.image_id)], data)
config = shared / run / "pose/train/pytorch_config.yaml"
finder = saved_version(shared / "release" / "detector", 10)
for body, head in ((30, 6), (6, 30)):
    mixed = {**saved[body], "model": dict(saved[body]["model"])}
    for part_name, which in rows.items():
        for kind in ("weight", "bias"):
            key = f"heads.bodypart.{part_name}.final_conv.{kind}"
            changed = mixed["model"][key].clone()
            changed[which] = saved[head]["model"][key][which]
            mixed["model"][key] = changed
    file = out / f"{run}-body{body}-hips{head}.pt"
    torch.save(mixed, file)
    made = run_shared(part, config, file, finder, "cuda:0")
    made.to_parquet(out / f"{run}-body{body}-hips{head}_{frames}.parquet")
    file.unlink()
    of_hips = made[made.keypoint.isin(["hindJointL", "hindJointR"])]
    sure = of_hips.groupby("keypoint").confidence.agg(
        sure=lambda c: (c >= 0.5).mean() * 100, median="median"
    )
    print(f"model of epoch {body} with the hip rows of epoch {head}, {frames}:")
    print(sure.round(2).to_string())
