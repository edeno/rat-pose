"""New-rig frames by rig: whole image against find-then-crop, after the fact.

Needs the predictions that whole_frame_score.py keeps. Table to
runs/shared/whole_frame/held/by_rig.csv.
"""

from pathlib import Path

import pandas as pd

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong, right_animal_rate
from rat_pose.report import common_points, score_run, scoring_images
from rat_pose.splits import TEST

data, runs = Path("data-final"), Path("runs/shared")
images, points, _ = read_dataset(data)
held = scoring_images(
    images[images.split.isin(["val", *TEST])], load_adaptation_videos(), set()
)
new = held[held.split == "test_new_rig"]
col = "environment"
folders = {
    n: runs / n / "held" for n in ["whole_frame", "whole_frame_seed1", "crop_plain"]
}
folders["final_both"] = runs / "final_both/test/pose030_finder010_room"
rows = []
for rig, part in new.groupby(col):
    for name, folder in folders.items():
        scored = common_points(
            score_run(folder, data, part, hide_blanks=True, checked_leds=True)
        )
        made = pd.read_parquet(folder / "predictions.parquet")
        row = {
            "rig": rig,
            "model": name,
            "frames": scored.image_id.nunique(),
            "usable_at_5": match_rate_at_wrong(scored, 0.05).usable,
        }
        if made.box_x.notna().any():
            row["rat_found"] = right_animal_rate(made, points, part)
        rows.append(row)
t = pd.DataFrame(rows)
print(t.pivot(index="rig", columns="model", values="usable_at_5").round(3).to_string())
print(t.pivot(index="rig", columns="model", values="rat_found").round(3).to_string())
print(t.groupby("rig").frames.first())
t.to_csv(runs / "whole_frame/held/by_rig.csv", index=False)
