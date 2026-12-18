"""Adapt a shared model to a held-out animal, and score it on the animal's other videos.

    uv run scripts/adapt_to_animal.py all296 rs45 --frames 10 --steps 2000

Saves the new pose model and its predictions in ``runs/adapted/NAME``. With
``--frames 0`` it scores the shared model on the same frames. ``--finder-steps``
continues the rat finder on the same frames as well, which a rig the finder has not
seen needs.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from rat_pose.adaptation import (
    adapt_finder,
    adapt_pose,
    choose_frames,
    finder_entries,
    load_adaptation_videos,
    mix_frames,
    test_frames,
)
from rat_pose.build import read_dataset
from rat_pose.coco import body_lengths, to_coco
from rat_pose.predict import run_shared
from rat_pose.report import common_points, score_run, summarize_run
from rat_pose.train import (
    balance,
    hide_led_blanks,
    saved_version,
    select_training,
    uses_scene,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="run to start from")
    parser.add_argument("animal")
    parser.add_argument("--videos", nargs="+", help="instead of adaptation_sets.yaml")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--rate", type=float, default=1e-5)
    parser.add_argument("--base-share", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pose", type=int, default=30, help="saved epoch")
    parser.add_argument("--finder-run", default="room")
    parser.add_argument("--finder", type=int, default=10, help="saved epoch")
    parser.add_argument("--finder-steps", type=int, default=0, help="0 keeps it")
    parser.add_argument("--finder-rate", type=float, default=3e-5)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()

    images, points, disputed = read_dataset(args.data)
    videos = args.videos or load_adaptation_videos()[args.animal]
    if set(images.animal[images.video.isin(videos)]) != {args.animal}:
        parser.error(f"those videos are not all of {args.animal}")
    held_out = test_frames(images, args.animal, videos)
    shared = args.runs / "shared"
    config = shared / args.base / "pose/train/pytorch_config.yaml"
    pose = saved_version(shared / args.base / "pose", args.pose)
    finder = saved_version(shared / args.finder_run / "detector", args.finder)
    scene = uses_scene(yaml.safe_load(config.read_text()))

    def with_input(table: pd.DataFrame) -> pd.DataFrame:
        """These images as the model reads them, with the scene channel or not."""
        from rat_pose.scene import scene_images

        return scene_images(table, args.data) if scene else table

    name = f"{args.base}_{args.animal}_n{args.frames}_s{args.seed}"
    if args.frames:
        name += f"_{args.steps}_{args.rate:g}_{args.base_share:g}"
        if args.finder_steps:
            name += f"_f{args.finder_steps}_{args.finder_rate:g}"
    folder = (args.runs / "adapted" / name).resolve()
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps(vars(args), default=str, indent=1))
    minutes = 0.0
    if args.frames:
        chosen = images[
            images.image_id.isin(choose_frames(images, videos, args.frames, args.seed))
        ]
        assert not set(chosen.image_id) & set(held_out.image_id)
        (folder / "frames.txt").write_text("\n".join(chosen.image_id))
        base = select_training(images)
        # only what would be known about a new animal
        lengths = body_lengths(pd.concat([base, chosen]), points)
        new = to_coco(
            with_input(chosen),
            hide_led_blanks(chosen, points, disputed),
            lengths,
            tail_room=True,
        )
        known = None
        if args.base_share:
            known = to_coco(
                with_input(base),
                hide_led_blanks(base, points, disputed),
                lengths,
                tail_room=True,
            )
            known = balance(known, dict(zip(base.path, base.animal, strict=True)))
        mixed = mix_frames(new, known, args.steps, args.base_share, args.seed)
        start = time.time()
        pose = adapt_pose(folder / "pose", mixed, config, pose, args.rate, args.seed)
        boxes = None
        if args.finder_steps:
            boxes = finder_entries(
                chosen, points, lengths, args.finder_steps, args.seed
            )
        if boxes:
            finder = adapt_finder(
                folder / "detector",
                boxes,
                config,
                finder,
                args.finder_rate,
                args.seed,
            )
        minutes = (time.time() - start) / 60
    run_shared(with_input(held_out), config, pose, finder, "cuda:0").to_parquet(
        folder / "predictions.parquet"
    )
    scored = common_points(score_run(folder, args.data, held_out))
    table = summarize_run(scored)
    table.to_csv(folder / "scores.csv", index=False)
    print(f"{name}: trained {minutes:.1f} min, {len(held_out)} test frames")
    print(table.to_string(index=False))
