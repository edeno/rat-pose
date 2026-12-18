"""Score a shared model on the test rats and rigs.

    uv run scripts/score_test.py RUN --pose 30 --finder-run room --finder 10

Do this once, for the model that was chosen on the validation rats: a model picked by
these scores would no longer be tested by them. Writes to a folder in
``runs/shared/RUN/test`` named after the saved versions:

- ``predictions.parquet``, which is kept and not predicted again
- ``scores.csv``: each keypoint in each test split, at the confidence that tracking
  counts as found, with the 95% range over rats and videos
- ``by_rig.csv``: each keypoint in each rig, with the threshold set on these frames as
  in the validation scores
- ``hard.csv``: the LEDs of the hard frames, by what makes them hard

Blank LEDs count as hidden where the recording usually labels them, and the LEDs of the
hard frames are judged by their checked labels.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong, right_animal_rate
from rat_pose.predict import run_shared
from rat_pose.report import (
    common_points,
    load_hard_frames,
    score_run,
    scoring_images,
    summarize_at,
    summarize_hard,
    summarize_run,
)
from rat_pose.splits import TEST
from rat_pose.tracks import SURE
from rat_pose.train import saved_version, uses_scene

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--pose", type=int, required=True, help="saved epoch")
    parser.add_argument("--finder-run", required=True)
    parser.add_argument("--finder", type=int, required=True, help="saved epoch")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs/shared"))
    args = parser.parse_args()

    run = args.runs / args.run
    images, points, _ = read_dataset(args.data)
    held = scoring_images(
        images[images.split.isin(TEST)], load_adaptation_videos(), set()
    )
    folder = (
        run / "test" / f"pose{args.pose:03}_finder{args.finder:03}_{args.finder_run}"
    )
    file = folder / "predictions.parquet"
    if not file.exists():
        config = run / "pose/train/pytorch_config.yaml"
        shown = held
        if uses_scene(yaml.safe_load(config.read_text())):
            from rat_pose.scene import scene_images

            shown = scene_images(held, args.data)
        folder.mkdir(parents=True, exist_ok=True)
        run_shared(
            shown,
            config,
            saved_version(run / "pose", args.pose),
            saved_version(args.runs / args.finder_run / "detector", args.finder),
            "cuda:0",
        ).to_parquet(file)
    scored = common_points(
        score_run(folder, args.data, held, hide_blanks=True, checked_leds=True)
    )

    pd.set_option("display.width", 200)
    tables = []
    for split, part in scored.groupby("split"):
        found = right_animal_rate(
            pd.read_parquet(file), points, held[held.image_id.isin(part.image_id)]
        )
        print(
            f"\n{split}: {part.animal.nunique()} rats, {part.image_id.nunique()} "
            f"frames, rat found in {found:.1%}, usable with 5% wrong allowed "
            f"{match_rate_at_wrong(part, 0.05).usable:.1%}, with 1% "
            f"{match_rate_at_wrong(part).usable:.1%}"
        )
        table = summarize_at(part, SURE)
        print(table.round(3).to_string(index=False))
        tables.append(table.assign(split=split))
    pd.concat(tables).to_csv(folder / "scores.csv", index=False)
    summarize_run(scored).to_csv(folder / "by_rig.csv", index=False)
    hard = summarize_hard(scored, load_hard_frames()[1], SURE)
    hard.to_csv(folder / "hard.csv", index=False)
    print("\nLEDs in the hard frames")
    print(hard.round(3).to_string(index=False))
