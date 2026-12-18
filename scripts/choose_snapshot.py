"""Score the saved versions of a shared model on the validation rats.

Compares the rat finders with the last pose model, then the pose models with the best
finder. A run trained with ``--practice`` is also scored on the rigs it left out, which
``new_rigs_5`` shows apart from the validation rats (``usual_5``).
Writes predictions and ``summary.csv`` to ``runs/shared/RUN/val``.

    uv run scripts/choose_snapshot.py RUN_NAME
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong, right_animal_rate
from rat_pose.predict import run_shared
from rat_pose.report import common_points, score_run
from rat_pose.splits import hold_out_practice_rigs, load_split_config
from rat_pose.train import uses_scene


def saved_versions(folder: Path) -> dict[int, Path]:
    """Snapshot files by epoch, earliest first."""
    files = {int(re.search(r"(\d+)\.pt$", p.name)[1]): p for p in folder.glob("*.pt")}
    return dict(sorted(files.items()))


def left_out_practice_rigs(part: Path) -> bool:
    """Whether this half of a model was trained with ``--practice``."""
    settings = json.loads((part / "run.json").read_text())
    return settings.get("practice") == "True"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--finder-run", help="take the rat finders from another run")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs/shared"))
    args = parser.parse_args()
    run = args.runs / args.run
    images, points, _ = read_dataset(args.data)
    finder_run = args.runs / (args.finder_run or args.run)
    practice = left_out_practice_rigs(run / "pose")
    if left_out_practice_rigs(finder_run / "detector") != practice:
        parser.error("only one of the two parts was trained with --practice")
    usual = images.image_id[images.split == "val"]
    if practice:
        images = hold_out_practice_rigs(images, load_split_config())
    images = images[images.split == "val"]
    config = run / "pose" / "train" / "pytorch_config.yaml"
    if uses_scene(yaml.safe_load(config.read_text())):
        from rat_pose.scene import scene_images

        images = scene_images(images, args.data)
    poses = saved_versions(run / "pose" / "train")
    finders = saved_versions(finder_run / "detector" / "train")
    source = f"_{args.finder_run}" if args.finder_run else ""
    done: dict[tuple[int, int], dict] = {}

    def evaluate(pose: int, finder: int) -> float:
        """Usable rate at 1% wrong; predicts only what is not saved yet."""
        if (pose, finder) not in done:
            folder = run / "val" / f"pose{pose:03}_finder{finder:03}{source}"
            file = folder / "predictions.parquet"
            if not file.exists():
                folder.mkdir(parents=True, exist_ok=True)
                table = run_shared(
                    images, config, poses[pose], finders[finder], "cuda:0"
                )
                table.to_parquet(file)
            table = pd.read_parquet(file)
            scored = common_points(
                score_run(folder, args.data, images, hide_blanks=True)
            )
            strict = match_rate_at_wrong(scored)
            done[pose, finder] = {
                "pose": pose,
                "finder": finder,
                "points": len(scored),
                "usable": strict.usable,
                "usable_5": match_rate_at_wrong(scored, 0.05).usable,
                "threshold": strict.threshold,
                "right_animal": right_animal_rate(
                    table, points, images[images.image_id.isin(scored.image_id)]
                ),
            }
            if practice:
                known = scored.image_id.isin(usual)
                for name, part in (("usual", known), ("new_rigs", ~known)):
                    point = match_rate_at_wrong(scored[part], 0.05)
                    done[pose, finder][f"{name}_5"] = point.usable
            print(done[pose, finder], flush=True)
        return done[pose, finder]["usable"]

    best_finder = max(finders, key=lambda finder: evaluate(max(poses), finder))
    best_pose = max(poses, key=lambda pose: evaluate(pose, best_finder))
    summary = pd.DataFrame(done.values())
    summary["chosen"] = (summary.pose == best_pose) & (summary.finder == best_finder)
    summary.to_csv(run / "val" / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
