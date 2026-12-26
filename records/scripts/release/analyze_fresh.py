"""Track the fresh test's recordings with DeepLabCut's own analyze_videos.

usage: analyze_fresh.py PROJECT OUT VIDEO...   (a DeepLabCut project folder; one GPU)

Nothing of this repository is loaded: this is what a user of the project gets.
"""

import sys
from pathlib import Path

import deeplabcut

project, out, videos = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)
deeplabcut.analyze_videos(
    str(project / "config.yaml"), videos, destfolder=str(out), batch_size=8
)
