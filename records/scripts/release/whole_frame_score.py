"""Whole image against find-then-crop for DeepLabCut, on the held-out frames.

usage: whole_frame_score.py [NAME ...]

Scores `whole_frame` (one model on the whole image) and `crop_plain` (the crop half of
find-then-crop from the same frames, start and epochs, behind the rat finder `room`) on
the validation rats, new rats and new rigs of data-final, with `final_both` beside them.
Other runs can be named instead (`whole_frame_seed1`; a name starting with `crop` is a
crop model). Predictions are kept in runs/shared/NAME/held and not made again; the
table goes to runs/shared/whole_frame/held/scores.csv. The new rats and rigs were
already looked at, so that look is after the fact.
"""

import sys
from pathlib import Path

import pandas as pd

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong, right_animal_rate
from rat_pose.predict import run_shared, run_whole
from rat_pose.report import common_points, score_run, scoring_images, summarize_at
from rat_pose.splits import TEST
from rat_pose.train import saved_version

data, runs = Path("data-final"), Path("runs/shared")
images, points, _ = read_dataset(data)
held = scoring_images(
    images[images.split.isin(["val", *TEST])], load_adaptation_videos(), set()
)


def predicted(name: str) -> Path:
    """The folder of a run's predictions on the held-out frames, made if missing."""
    folder = runs / name / "held"
    file = folder / "predictions.parquet"
    if not file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = "pose" if name.startswith("crop") else "whole"
        config = runs / name / part / "train/pytorch_config.yaml"
        pose = saved_version(runs / name / part, 30)
        if part == "whole":
            table = run_whole(held, config, pose, "cuda:0")
        else:
            finder = saved_version(runs / "room/detector", 10)
            table = run_shared(held, config, pose, finder, "cuda:0")
        table.to_parquet(file)
    return folder


scored_before = {
    "val": runs / "final_both/val/pose030_finder010_room",
    "test_new_animal": runs / "final_both/test/pose030_finder010_room",
    "test_new_rig": runs / "final_both/test/pose030_finder010_room",
}
names = sys.argv[1:] or ["whole_frame", "crop_plain"]
rows = []
for split, before in scored_before.items():
    part = held[held.split == split]
    for name in [*names, "final_both"]:
        folder = before if name == "final_both" else predicted(name)
        scored = common_points(
            score_run(folder, data, part, hide_blanks=True, checked_leds=split != "val")
        )
        at_5 = match_rate_at_wrong(scored, 0.05)
        half = summarize_at(scored, 0.5, draws=200).set_index("keypoint")
        row = {"split": split, "model": name, "frames": scored.image_id.nunique()}
        made = pd.read_parquet(folder / "predictions.parquet")
        if made.box_x.notna().any():
            row["rat_found"] = right_animal_rate(made, points, part)
        row |= {"usable_at_5_wrong": at_5.usable, "threshold": at_5.threshold}
        row |= {f"usable_0.5_{k}": half.usable[k] for k in half.index}
        row |= {"wrong_0.5_all": half.wrong["all"]}
        rows.append(row)
        print(row, flush=True)
out = runs / "whole_frame/held/scores.csv"
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
