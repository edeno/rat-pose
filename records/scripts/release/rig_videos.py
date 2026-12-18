"""List whole recordings of a test rig, to track them as a user would.

usage: rig_videos.py DATA RIG PER_RAT

Prints ``VIDEO RECORDING`` for the first PER_RAT videos, by name, of each rat of RIG.
The recording is the one in the DeepLabCut project the labelled frames came from.
"""

import sys
from pathlib import Path

import pandas as pd

data, rig, per_rat = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
images = pd.read_parquet(data / "images.parquet")
images = images[images.environment == rig]
sources = pd.read_parquet(data / "sources.parquet").drop_duplicates("image_id")
images = images.merge(sources[["image_id", "source_project", "folder"]], on="image_id")
for _, videos in images.groupby("animal"):
    for video in sorted(videos.video.unique())[:per_rat]:
        first = videos[videos.video == video].iloc[0]
        recording = Path(first.source_project) / "videos" / f"{first.folder}.mp4"
        if recording.exists():
            print(video, recording)
        else:
            print(f"no recording for {video}: {recording}", file=sys.stderr)
