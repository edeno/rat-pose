"""Put a trained pose model and rat finder into one folder that people can use.

    uv run scripts/save_model.py RUN FOLDER --pose 30 --finder-run room --finder 10

The folder's name becomes the model's name.
"""

import argparse
import json
from pathlib import Path

from rat_pose.model import save_model
from rat_pose.train import saved_version

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pose", type=int, required=True, help="saved epoch")
    parser.add_argument("--finder-run", required=True)
    parser.add_argument("--finder", type=int, required=True, help="saved epoch")
    parser.add_argument("--runs", type=Path, default=Path("runs/shared"))
    args = parser.parse_args()

    pose_run = args.runs / args.run / "pose"
    finder_run = args.runs / args.finder_run / "detector"
    model = save_model(
        args.folder,
        args.folder.name,
        pose_run / "train/pytorch_config.yaml",
        saved_version(pose_run, args.pose),
        saved_version(finder_run, args.finder),
        pose_run=json.loads((pose_run / "run.json").read_text()),
        finder_run=json.loads((finder_run / "run.json").read_text()),
    )
    print(f"saved {model.version} in {model.folder}")
