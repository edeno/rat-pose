"""Save the finder's best boxes for every frame: save_boxes.py VIDEO OUT.parquet"""

import sys
from pathlib import Path

import pandas as pd
import torch
from deeplabcut.pose_estimation_pytorch import get_detector_inference_runner
from deeplabcut.pose_estimation_pytorch.config import PoseConfig

from rat_pose.predict import MIN_BOX_SCORE, open_video, use_one_thread

torch.set_num_threads(4)
video, out = sys.argv[1:]
(finder_file,) = Path("runs/shared/room/detector/train").glob("*-010.pt")
settings = PoseConfig.from_any("runs/shared/all296/pose/train/pytorch_config.yaml")
settings["detector"]["model"]["box_score_thresh"] = MIN_BOX_SCORE
use_one_thread(settings)
finder = get_detector_inference_runner(
    model_config=settings,
    snapshot_path=finder_file,
    device="cuda:0",
    max_individuals=5,
    batch_size=16,
)
rows = [
    (frame, rank, *box, score)
    for frame, found in enumerate(finder.inference(images=open_video(video)))
    for rank, (box, score) in enumerate(
        zip(found["bboxes"], found["bbox_scores"], strict=True)
    )
]
names = ["frame", "rank", "x", "y", "w", "h", "score"]
pd.DataFrame(rows, columns=names).to_parquet(out)
print(len(rows), "boxes")
