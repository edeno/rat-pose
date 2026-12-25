"""Score a model folder on one rat's labelled frames in a test rig.

usage: self_taught_check.py MODEL RAT [RIG]

For a model that ``rat-pose adapt --tracked`` made from the rat's first two recordings:
the rat's other videos, the rig's other rats (300 frames) and the validation rats.
"""

import sys
from pathlib import Path

from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong, right_animal_rate
from rat_pose.model import load_model
from rat_pose.predict import run_shared
from rat_pose.report import common_points, score_run
from rat_pose.scene import scene_images

model, rat = load_model(Path(sys.argv[1])), sys.argv[2]
place = sys.argv[3] if len(sys.argv) > 3 else "fork-track"
data = Path("data-final")
images, points, _ = read_dataset(data)
rig = images[images.environment == place]
mine = rig[rig.animal == rat]
tests = {
    "own other videos": mine[~mine.video.isin(sorted(mine.video.unique())[:2])],
    "rig's other rats": rig[rig.animal != rat].sample(300, random_state=0),
    "validation rats": images[images.split == "val"],
}
for part, held in tests.items():
    out = Path("runs/self_taught_check") / model.folder.name / part.replace(" ", "_")
    out.mkdir(parents=True)
    shown = scene_images(held, data)
    made = run_shared(shown, model.config, model.pose, model.finder, "cuda:0")
    made.to_parquet(out / "predictions.parquet")
    scored = common_points(score_run(out, data, held))
    print(
        f"{model.version} | {part}: {len(held)} frames, rat found "
        f"{right_animal_rate(made, points, held):.3f}, usable at 5% wrong "
        f"{match_rate_at_wrong(scored, 0.05).usable:.3f}",
        flush=True,
    )
