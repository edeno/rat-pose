"""Command line entry point."""

import argparse
from pathlib import Path


def main() -> None:
    """Run ``rat-pose build-dataset`` or ``rat-pose video-sheets``."""
    parser = argparse.ArgumentParser(prog="rat-pose")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("build-dataset", "merge the lab's DeepLabCut labels into one dataset"),
        ("video-sheets", "draw one labelled frame per video, to check camera views"),
    ):
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    import pandas as pd

    from rat_pose.build import build_dataset, summarize
    from rat_pose.sheets import video_sheets

    if args.command == "build-dataset":
        build_dataset(args.data)
        print(summarize(args.data))
    else:
        images = pd.read_parquet(args.data / "images.parquet")
        points = pd.read_parquet(args.data / "points.parquet")
        for path in video_sheets(images, points, args.data / "sheets"):
            print(path)
