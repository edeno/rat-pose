"""Write SLEAP label files for one skeleton, a file for each split.

    uv run --no-group dlc --group sleap scripts/sleap_labels.py core \\
        --points greenLED redLED_C tailBase

Only frames in which every point of the skeleton is placed or known to be out of sight
are written (``rat_pose.sleap.labels.fit_frames``). An LED left blank is taken as hidden
where its recording usually labels it, as in the DeepLabCut training.

With --empty-share, the pictures of scripts/empty_scenes.py are added to the training
file as frames with no rat, repeated until they are that share of it. SLEAP uses them
only when a training sets ``data_config.use_negative_frames``.
"""

import argparse
import math
from pathlib import Path

import pandas as pd

from rat_pose.build import load_corrections, read_dataset
from rat_pose.sleap.labels import fit_frames, to_labels
from rat_pose.training_data import hide_lab_blanks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="folder under --out")
    parser.add_argument("--points", nargs="+", required=True, help="the skeleton")
    parser.add_argument("--data", type=Path, default=Path("data-final"))
    parser.add_argument("--out", type=Path, default=Path("runs/sleap"))
    parser.add_argument("--empty-share", type=float, default=0.0)
    args = parser.parse_args()

    images, points, disputed = read_dataset(args.data)
    images = images[images.split != "excluded"]
    points = hide_lab_blanks(images, points, disputed, load_corrections())
    folder = args.out / args.name
    folder.mkdir(parents=True, exist_ok=True)
    for split, part in images.groupby("split"):
        fit = fit_frames(part, points, args.points)
        empty, repeats = [], 1
        if args.empty_share and split == "train":
            empty = pd.read_parquet(args.data / "empty.parquet").path.tolist()
            wanted = args.empty_share / (1 - args.empty_share) * len(fit)
            repeats = math.ceil(wanted / len(empty))
            print(f"{len(empty)} empty pictures, each {repeats} times")
        labels = to_labels(fit, points, args.points, empty, repeats)
        labels.save(str(folder / f"{split}.slp"))
        fit.to_parquet(folder / f"{split}.parquet")
        rats, rigs = fit.animal.nunique(), fit.environment.nunique()
        print(f"{split}: {len(fit)} of {len(part)} frames, {rats} rats, {rigs} rigs")


if __name__ == "__main__":
    main()
