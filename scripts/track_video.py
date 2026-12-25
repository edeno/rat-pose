"""Track one video with a trained shared model.

    uv run scripts/track_video.py RUN VIDEO OUT.parquet --pose 12 --finder 2
    uv run scripts/track_video.py RUN VIDEO OUT.parquet --pose 12 --whole

With --whole RUN is a model that looks at the whole image and has no rat finder.

A bare .h264 recording is first copied into an MP4 beside OUT, without re-encoding.
"""

import argparse
import subprocess
from pathlib import Path

import torch

from rat_pose.predict import track_video, track_whole
from rat_pose.train import saved_version

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pose", type=int, required=True, help="saved epoch")
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--finder", type=int, help="saved epoch")
    how.add_argument("--whole", action="store_true", help="a model without a finder")
    parser.add_argument("--finder-run", help="take the rat finder from another run")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seconds", type=float, help="only the first part")
    parser.add_argument("--fps", type=float, help="needed for a .h264 recording")
    args = parser.parse_args()
    if args.video.suffix == ".h264" and not args.fps:
        parser.error("a .h264 recording needs --fps")

    if args.whole and args.finder_run:
        parser.error("--whole takes no finder")

    run = Path("runs/shared") / args.run
    weights = run / ("whole" if args.whole else "pose")
    pose = saved_version(weights, args.pose)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    video = args.video
    if video.suffix == ".h264" or args.seconds:
        video = args.out.with_suffix(".mp4")
        part = ["-t", str(args.seconds)] if args.seconds else []
        rate = ["-framerate", str(args.fps)] if args.video.suffix == ".h264" else []
        command = ["ffmpeg", "-y", "-v", "error", *rate, "-i", str(args.video), *part]
        subprocess.run([*command, "-c", "copy", str(video)], check=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    config = weights / "train/pytorch_config.yaml"
    if args.whole:
        table = track_whole(video, config, pose, device, args.batch)
    else:
        finder_run = run.with_name(args.finder_run) if args.finder_run else run
        finder = saved_version(finder_run / "detector", args.finder)
        table = track_video(video, config, pose, finder, device, args.batch)
    table.to_parquet(args.out)
    print(f"{table.image_id.nunique()} frames saved to {args.out}")
