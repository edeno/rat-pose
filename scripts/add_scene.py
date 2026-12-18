"""Save a copy of each training and validation image with the scene channel.

    uv run scripts/add_scene.py

``--splits`` names other parts of the dataset, such as the test images.

The empty scene comes from the labelled frames of the same video. Frames we labelled
ourselves are whole pictures, while projects may have cropped theirs, so for those it
comes from the recording, RECORDINGS/VIDEO.mp4. See rat_pose.scene.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.scene import EmptyScene, save_with_scene, spread_frames


def add_scene(paths: dict[str, str], folder: Path, recording: Path | None) -> int:
    """Write one video's images to ``folder``; return how many have no known scene."""
    cv2.setNumThreads(1)
    frames = np.stack([cv2.imread(path) for path in paths.values()])
    known = spread_frames(recording) if recording else frames[..., ::-1]
    return save_with_scene(
        dict(zip(paths, frames, strict=True)), folder, EmptyScene(known)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--recordings", type=Path, default=Path("runs/mining"))
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    folder = args.data / "with_scene"
    folder.mkdir(exist_ok=True)
    images = pd.read_parquet(args.data / "images.parquet")
    images = images[images.split.isin(args.splits)]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {
            (video, ours): pool.submit(
                add_scene,
                dict(zip(g.image_id, g.path, strict=True)),
                folder,
                args.recordings / f"{video}.mp4" if ours else None,
            )
            for (video, ours), g in images.groupby(["video", images.project_count == 0])
        }
        unknown = {video: job.result() for video, job in jobs.items()}
    print(f"{len(images)} images saved to {folder}, {sum(unknown.values())} of them")
    print(f"without a known scene, in {sum(map(bool, unknown.values()))} videos")
