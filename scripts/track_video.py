"""Track one video with a trained shared model.

    uv run scripts/track_video.py RUN VIDEO OUT.parquet --pose 12 --finder 2

A bare .h264 recording is first copied into an MP4 beside OUT, without re-encoding.
"""

import argparse
import subprocess
from pathlib import Path

import torch

from rat_pose.predict import track_video

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pose", type=int, required=True, help="saved epoch")
    parser.add_argument("--finder", type=int, required=True, help="saved epoch")
    parser.add_argument("--finder-run", help="take the rat finder from another run")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seconds", type=float, help="only the first part")
    args = parser.parse_args()

    run = Path("runs/shared") / args.run
    (pose,) = (run / "pose/train").glob(f"*-{args.pose:03}.pt")
    finder_run = run.with_name(args.finder_run) if args.finder_run else run
    (finder,) = (finder_run / "detector/train").glob(f"*-{args.finder:03}.pt")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    video = args.video
    if video.suffix == ".h264" or args.seconds:
        video = args.out.with_suffix(".mp4")
        part = ["-t", str(args.seconds)] if args.seconds else []
        command = ["ffmpeg", "-y", "-v", "error", "-i", str(args.video), *part]
        subprocess.run([*command, "-c", "copy", str(video)], check=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    config = run / "pose/train/pytorch_config.yaml"
    table = track_video(video, config, pose, finder, device, args.batch)
    table.to_parquet(args.out)
    print(f"{table.image_id.nunique()} frames saved to {args.out}")
