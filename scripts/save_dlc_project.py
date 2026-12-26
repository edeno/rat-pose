"""Save a trained whole-image model as an ordinary DeepLabCut project.

    uv run scripts/save_dlc_project.py RUN FOLDER --name ratpose

DeepLabCut stores the project's full path, so give the folder where it will stay.
"""

import argparse
from pathlib import Path

from rat_pose.dlc_project import EPOCH, save_project
from rat_pose.train import saved_version

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--name", default="ratpose", help="part of output file names")
    parser.add_argument("--runs", type=Path, default=Path("runs/shared"))
    args = parser.parse_args()

    part = args.runs / args.run / "whole"
    config, weights = part / "train/pytorch_config.yaml", saved_version(part, EPOCH)
    print(save_project(args.folder, args.name, config, weights))
