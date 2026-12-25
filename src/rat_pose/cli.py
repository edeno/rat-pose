"""Command line entry point."""

import argparse
import os
import subprocess
from pathlib import Path

THREADS = 4
FEW = 20  # labelled frames; with no more, adapting made some rats slightly worse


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
            pass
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
    run.add_argument(
        "--fps", type=float, help="frames per second: .h264 does not state it"
    )
    run.add_argument("--gpu", help="as nvidia-smi counts them; default: the emptiest")

    run = command("pick-frames", "make a DeepLabCut project with frames to correct")
    run.add_argument("project", type=Path, help="new folder")
    run.add_argument("tracked", type=Path, nargs="+", help="_summary.json of 'track'")
    run.add_argument(
        "--frames", type=int, default=20, help="over all videos together (%(default)s)"
    )
    run.add_argument("--seed", type=int, default=0)

    run = command(
        "adapt", "make a version of a model for one rat, from its labels or its tracks"
    )
    run.add_argument("model", type=Path, help="model folder, which is not changed")
    run.add_argument(
        "projects", type=Path, nargs="*", help="DeepLabCut projects with checked labels"
    )
    run.add_argument(
        "--tracked",
        type=Path,
        nargs="+",
        metavar="SUMMARY",
        help="instead of projects: _summary.json of 'track' with this model. The rat "
        "finder learns the frames in which the model was sure of the rat, without "
        "labels; the pose model stays as it is",
    )
    run.add_argument(
        "--frames",
        type=int,
        default=50,
        help="with --tracked: frames to learn, over all videos together (%(default)s)",
    )
    run.add_argument("--animal", required=True, help="name to save with the model")
    run.add_argument("--out", type=Path, required=True, help="new model folder")
    run.add_argument("--gpu", help="as nvidia-smi counts them; default: the emptiest")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--keep-finder",
        action="store_true",
        help="teach the labels to the pose model only, not to the rat finder",
    )
    run.add_argument(
        "--checked",
        action="store_true",
        help="you looked at the drafted labels, also where nothing had to move",
    )
    run.add_argument(
        "--new-hips",
        action="store_true",
        help="the hips are on the haunch, as in the labelling guide, in projects that "
        "pick-frames did not make; without this they are left out",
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
        _track(parser, args)
    elif args.command == "pick-frames":
        _pick_frames(args)
    elif args.command == "adapt":
        if bool(args.projects) == bool(args.tracked):
            parser.error(
                "give projects with labels, or --tracked with summaries: one of them"
            )
        if args.tracked and args.keep_finder:
            parser.error(
                "--tracked teaches the rat finder alone: leave out --keep-finder"
            )
        (_teach_finder if args.tracked else _adapt)(args)
    else:
        _build(args)


def _track(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    missing = [str(v) for v in args.videos if not v.exists()]
    if missing:
        parser.error(f"no such video: {', '.join(missing)}")
    if len({v.stem for v in args.videos}) < len(args.videos):
        parser.error("two videos have the same file name: give each its own --out")
    device = use_gpu(args.gpu)
    import cv2
    import torch

    from rat_pose.model import load_model
    from rat_pose.tracking import report, track

    # one thread per core made tracking slower, 11 against 18 frames a second
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(THREADS)
    model = load_model(args.model)
    failed = []
    for video in args.videos:
        try:
            files = track(
                model, video, args.out, device, clip=not args.no_clip, fps=args.fps
            )
        except ValueError as error:  # the others can still be tracked
            failed.append(str(error))
            print(f"NOT TRACKED: {error}")
        else:
            print(report(files))
    if failed:
        raise ValueError("\n".join(["not tracked:", *failed]))


def _pick_frames(args: argparse.Namespace) -> None:
    from rat_pose.labelling import pick_frames

    count = pick_frames(args.tracked, args.project, args.frames, seed=args.seed)
    print(f"{count} frames to correct in {args.project}")


def _teach_finder(args: argparse.Namespace) -> None:
    device = use_gpu(args.gpu)
    from rat_pose.model import load_model
    from rat_pose.teaching import teach_finder

    made = teach_finder(
        load_model(args.model),
        args.tracked,
        args.animal,
        args.out,
        device,
        n=args.frames,
        seed=args.seed,
    )
    frames = len(made.info["frames"])
    print(f"saved {made.version} in {made.folder}")
    print(f"the rat finder learned {frames} frames; the pose model is unchanged")
    for video, share in made.info["confirmed"].items():
        print(f"  {video}: the model was sure of the rat in {share:.1%} of frames")
    if frames < args.frames:
        print(f"fewer than the {args.frames} asked for: sure in too few of a video")
    print("track a video with the new model and watch the clip")


def _adapt(args: argparse.Namespace) -> None:
    device = use_gpu(args.gpu)
    from rat_pose.keypoints import REDEFINED
    from rat_pose.model import load_model
    from rat_pose.teaching import adapt

    made = adapt(
        load_model(args.model),
        args.projects,
        args.animal,
        args.out,
        device,
        seed=args.seed,
        keep_finder=args.keep_finder,
        checked=args.checked,
        new_hips=args.new_hips,
    )
    frames, reach = len(made.info["frames"]), made.info["finder_frames"]
    print(f"saved {made.version} in {made.folder}, from {frames} frames")
    if drafts := made.info["frames_as_drafted"]:
        print(f"{drafts} of them are exactly as the model drafted them")
    if left_out := made.info["left_out"]:
        counts = ", ".join(f"{k} ({n})" for k, n in left_out.items())
        print(f"labels left out, as they may mark another spot: {counts}")
        if REDEFINED & set(left_out):
            print("if these hips are on the haunch, adapt again with --new-hips")
    if not args.keep_finder and not reach:
        print("the rat finder is unchanged: no frame has labels beyond the head")
    elif reach and reach < frames:
        print(
            f"the rat finder learned {reach} of them: the rest have no label at "
            "the rear, which shows how far the rat reaches"
        )
    if frames <= FEW:
        print(f"with {FEW} frames or fewer a model can get slightly worse")
    print("track a video you kept out with both models and compare the clips")
    dark = made.info.get("frames_without_scene")
    if dark:
        print(f"{dark} of them are in a light too rare to compare with the scene")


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
