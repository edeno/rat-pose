"""Score the existing lab models and the one-animal models on held-out frames.

Writes ``lab_models.csv`` (every held-out frame) and ``new_animals.csv`` (lab and
one-animal models on the same frames of each adaptation animal) to the runs folder.

    uv run scripts/score_baselines.py
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from rat_pose.adaptation import load_adaptation_videos, test_frames
from rat_pose.report import MIN_POINTS, score_run, summarize_run

RUN_NAME = re.compile(
    r"(?P<animal>[^_]+)_n(?P<frames>\d+)_s(?P<seed>\d+)_(?P<settings>.+)"
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("animals", nargs="*", default=["mango", "sc137", "sc157"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()

    images = pd.read_parquet(args.data / "images.parquet")
    folders = [p.parent for p in args.runs.glob("*/raw.csv")]
    lab = {
        f.name: score_run(f, args.data) for f in [*folders, args.runs / "superanimal"]
    }
    everywhere = [summarize_run(s).assign(model=name) for name, s in lab.items()]
    pd.concat(everywhere).to_csv(args.runs / "lab_models.csv", index=False)

    rows = []
    for animal in args.animals:
        frames = test_frames(images, animal, load_adaptation_videos()[animal])
        for name, scored in lab.items():
            mine = scored[scored.image_id.isin(frames.image_id)]
            if len(mine):
                rows.append(summarize_run(mine).assign(model=name, animal=animal))
        for file in (args.runs / "one_animal").glob(f"{animal}_n*/predictions.parquet"):
            run = RUN_NAME.match(file.parent.name).groupdict()
            scored = score_run(file.parent, args.data, frames)
            rows.append(summarize_run(scored).assign(model="one animal", **run))
    table = pd.concat(rows)
    table = table[table.points >= MIN_POINTS]
    table.to_csv(args.runs / "new_animals.csv", index=False)
    table = table.assign(
        model=table.model + " " + table.frames.fillna(""),
        settings=table.settings.fillna("lab model"),
    )
    print(
        table.pivot_table(
            index=["animal", "environment", "keypoint"],
            columns=["settings", "model"],
            values="usable_5",
        ).round(2)
    )
