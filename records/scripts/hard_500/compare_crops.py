"""Practice new-rig test: the tight crop against the roomy crops, per keypoint and rig.

Each run uses the rat finder trained with its own crop and the finder version chosen for it,
so a difference includes any difference between the finders.
"""

from pathlib import Path

import pandas as pd

from rat_pose.metrics import match_rate_at_wrong, paired_difference
from rat_pose.report import common_points, score_run
from rat_pose.splits import hold_out_practice_rigs, load_split_config

RUNS, DATA = Path("runs/shared"), Path("data")
CHOSEN = {
    "practice_vary": (30, 10),
    "practice_vary_room": (30, 8),
    "practice_vary_room384": (30, 8),
}
images = pd.read_parquet(DATA / "images.parquet")
images = images[images.split.isin(["train", "val"])]
held = hold_out_practice_rigs(images, load_split_config())
held = held[held.split == "val"]
where = held.set_index("image_id")
first_val = set(images.image_id[images.split == "val"])

scores = {}
for run, (pose, finder) in CHOSEN.items():
    (folder,) = (RUNS / run / "val").glob(f"pose{pose:03}_finder{finder:03}*")
    t = common_points(score_run(folder, DATA, held, hide_blanks=True))
    t["rig"] = t.image_id.map(where.environment).fillna("unnamed")
    t["usual"] = t.image_id.isin(first_val)
    scores[run] = t

tight = scores["practice_vary"]
for allowed in (0.05, 0.01):
    base = match_rate_at_wrong(tight, allowed)
    print(f"== at {allowed:.0%} wrong; tight {base.usable:.3f}")
    for run in list(CHOSEN)[1:]:
        m = match_rate_at_wrong(scores[run], allowed)
        d = paired_difference(scores[run], m.threshold, tight, base.threshold, n=1000)
        print(
            run,
            f"{m.usable:.3f}",
            (d.usable * 100).quantile([0.025, 0.975]).round(1).tolist(),
        )
for by in ("keypoint", "rig", "usual"):
    table = {
        run: {k: match_rate_at_wrong(x, 0.05).usable * 100 for k, x in t.groupby(by)}
        for run, t in scores.items()
    }
    table = pd.DataFrame(table).round(0)
    table["points"] = tight.groupby(by).size()
    print(table.to_string(), "\n")
