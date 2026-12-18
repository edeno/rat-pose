"""Command line entry point."""

import argparse
import os
import subprocess
from pathlib import Path

THREADS = 4
ENOUGH = 20  # labelled frames; with fewer, adapting made some rats worse


def emptiest_gpu() -> str:
    """Number of the GPU with the most free memory, as nvidia-smi counts them."""
    command = ["nvidia-smi", "--query-gpu=index,memory.free"]
    command += ["--format=csv,noheader,nounits"]
    rows = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return max((r.split(", ") for r in rows.splitlines()), key=lambda r: int(r[1]))[0]


def use_gpu(number: str | None) -> str:
    """Show only this GPU to PyTorch, and return the device name. Call before torch."""
    if number is None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        try:
            number = emptiest_gpu()
        except (OSError, subprocess.CalledProcessError):
            number = None
    if number is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = number
        print(f"using GPU {number}")
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    print("no GPU found: this will be very slow")
    return "cpu"


def build_parser() -> argparse.ArgumentParser:
    """Options of every ``rat-pose`` command."""
    parser = argparse.ArgumentParser(prog="rat-pose")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=text, description=text)

    run = command("track", "track a rat in one or more videos")
    run.add_argument("model", type=Path, help="model folder")
    run.add_argument("videos", type=Path, nargs="+", help=".mp4 or .h264 recordings")
    run.add_argument("--out", type=Path, required=True, help="folder for the results")
    run.add_argument("--no-clip", action="store_true", help="skip the clip to look at")
    run.add_argument("--fps", type=float, help="frames per second, only for .h264")
    run.add_argument("--gpu", help="as nvidia-smi counts them; default: the emptiest")

    run = command("pick-frames", "make a DeepLabCut project with frames to correct")
    run.add_argument("project", type=Path, help="new folder")
    run.add_argument("tracked", type=Path, nargs="+", help="_summary.json of 'track'")
    run.add_argument(
        "--frames", type=int, default=20, help="over all videos together (%(default)s)"
    )
    run.add_argument("--seed", type=int, default=0)

    run = command("adapt", "make a version of a model for one rat, from its labels")
    run.add_argument("model", type=Path, help="model folder, which is not changed")
    run.add_argument("projects", type=Path, nargs="+", help="DeepLabCut projects")
    run.add_argument("--animal", required=True, help="name to save with the model")
    run.add_argument("--out", type=Path, required=True, help="new model folder")
    run.add_argument("--gpu", help="as nvidia-smi counts them; default: the emptiest")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--keep-finder",
        action="store_true",
        help="teach the labels to the pose model only, not to the rat finder",
    )

    for name, text in (
        ("build-dataset", "merge the lab's DeepLabCut labels into one dataset"),
        ("video-sheets", "draw one labelled frame per video, to check camera views"),
    ):
        command(name, text).add_argument("--data", type=Path, default=Path("data"))
    return parser


def main() -> None:
    """Run ``rat-pose COMMAND``, and explain unusable input without a traceback."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        _run(parser, args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        if args.command not in ("track", "pick-frames", "adapt"):
            raise
        raise SystemExit(f"rat-pose {args.command}: {error}") from error


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command == "track":
        missing = [str(v) for v in args.videos if not v.exists()]
        if missing:
            parser.error(f"no such video: {', '.join(missing)}")
        device = use_gpu(args.gpu)
        import cv2
        import torch

        from rat_pose.model import load_model
        from rat_pose.use import report, track

        # one thread per core made tracking slower, 11 against 18 frames a second
        torch.set_num_threads(THREADS)
        cv2.setNumThreads(THREADS)
        model = load_model(args.model)
        for video in args.videos:
            files = track(
                model, video, args.out, device, clip=not args.no_clip, fps=args.fps
            )
            print(report(files))
    elif args.command == "pick-frames":
        from rat_pose.use import pick_frames

        count = pick_frames(args.tracked, args.project, args.frames, args.seed)
        print(f"{count} frames to correct in {args.project}")
    elif args.command == "adapt":
        device = use_gpu(args.gpu)
        from rat_pose.model import load_model
        from rat_pose.use import adapt

        made = adapt(
            load_model(args.model),
            args.projects,
            args.animal,
            args.out,
            device,
            args.seed,
            args.keep_finder,
        )
        frames = len(made.info["frames"])
        print(f"saved {made.version} in {made.folder}, from {frames} frames")
        if not args.keep_finder and not made.info["settings"]["finder_steps"]:
            print("the rat finder is unchanged: no frame has labels beyond the head")
        if frames < ENOUGH:
            print(f"with fewer than {ENOUGH} frames a model can get worse: check it")
        dark = made.info.get("frames_without_scene")
        if dark:
            print(f"{dark} of them are in a light too rare to compare with the scene")
    else:
        _build(args)


def _build(args: argparse.Namespace) -> None:
    from rat_pose.build import build_dataset, read_dataset, summarize
    from rat_pose.sheets import video_sheets

    if args.command == "build-dataset":
        build_dataset(args.data)
        print(summarize(args.data))
    else:
        images, points, _ = read_dataset(args.data)
        for path in video_sheets(images, points, args.data / "sheets"):
            print(path)
