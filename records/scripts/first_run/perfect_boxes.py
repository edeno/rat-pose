import torch

torch.set_num_threads(20)
import pandas as pd, numpy as np
from pathlib import Path
from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
from deeplabcut.pose_estimation_pytorch.config import PoseConfig
from rat_pose.predict import to_table
from rat_pose.coco import to_coco, body_lengths
from rat_pose.metrics import score

D = Path("data")
I = pd.read_parquet(D / "images.parquet")
P = pd.read_parquet(D / "points.parquet")
L = body_lengths(I, P)
R = Path("runs/shared/first/pose/train")
body = P[
    (P.state == "placed") & P.keypoint.isin(["tailBase", "spine1", "hindJointL"])
].image_id
tr = I[(I.split == "train") & I.image_id.isin(body)]
tr = tr.groupby(["animal", "environment"], group_keys=False, dropna=False).apply(
    lambda d: d.sample(min(25, len(d)), random_state=0), include_groups=True
)
A = pd.concat([I[I.split == "val"], tr])
print(len(tr), "train frames", tr.animal.nunique(), "rats", flush=True)
c = to_coco(A, P, L)
path = {x["id"]: x["file_name"] for x in c["images"]}
box = {path[a["image_id"]]: a["bbox"] for a in c["annotations"]}
A = A[A.path.isin(box)]
cfg = PoseConfig.from_any(R / "pytorch_config.yaml")
for ep in (24, 6):
    r = get_pose_inference_runner(
        model_config=cfg,
        snapshot_path=next(R.glob(f"*-{ep:03}.pt")),
        device="cpu",
        max_individuals=1,
        batch_size=16,
    )
    out = r.inference(
        [
            (p, {"bboxes": np.array([box[p]], float), "bbox_scores": np.array([1.0])})
            for p in A.path
        ]
    )
    T = to_table(
        dict(zip(A.path, out)),
        dict(zip(A.path, A.image_id)),
        list(cfg["metadata"]["bodyparts"]),
        "gtbox",
    )
    z = score(T, P, A, L).merge(A[["image_id", "split"]], on="image_id")
    z.to_parquet(
        f"{S}/dive_gt{ep}.parquet"
        if 0
        else f"runs/scratch/dive_gt{ep}.parquet"
    )
    print(ep, len(z), flush=True)
