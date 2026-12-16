"""Practice new-rig test: usual image changes against more varied ones, same finder."""

from pathlib import Path

import pandas as pd

from rat_pose.metrics import match_rate_at_wrong, paired_difference
from rat_pose.report import common_points, score_run
from rat_pose.splits import hold_out_practice_rigs, load_split_config

RUNS, DATA = Path("runs/shared"), Path("data")
images = pd.read_parquet(DATA / "images.parquet")
images = images[images.split.isin(["train", "val"])]
held = hold_out_practice_rigs(images, load_split_config())
held = held[held.split == "val"]
where = held.set_index("image_id")
first_val = set(images.image_id[images.split == "val"])


def points(run, pose, finder):
    (folder,) = (RUNS / run / "val").glob(f"pose{pose:03}_finder{finder:03}*")
    return common_points(score_run(folder, DATA, held, hide_blanks=True))


a, b = points("practice", 30, 10), points("practice_vary", 30, 10)
ma, mb = match_rate_at_wrong(a, 0.05), match_rate_at_wrong(b, 0.05)
d = paired_difference(a, ma.threshold, b, mb.threshold, n=1000).usable * 100
print(
    f"all {ma.usable:.3f} {mb.usable:.3f} 95% of difference",
    d.quantile([0.025, 0.975]).round(1).tolist(),
)
for name, t in (("plain", a), ("varied", b)):
    t["environment"] = t.image_id.map(where.environment).fillna("unnamed")
    t["animal"] = t.image_id.map(where.animal)
    t["usual"] = t.image_id.isin(first_val)


def table(by):
    both = {
        k: {
            "plain": match_rate_at_wrong(x, 0.05).usable * 100,
            "varied": match_rate_at_wrong(b.loc[b[by] == k], 0.05).usable * 100,
            "points": len(x),
            "frames": x.image_id.nunique(),
            "rats": x.animal.nunique(),
        }
        for k, x in a.groupby(by)
    }
    print(pd.DataFrame(both).T.round(0).astype(int).to_string(), "\n")


table("keypoint")
table("environment")
table("usual")
for strict in (0.01,):
    print(
        "strict",
        match_rate_at_wrong(a, strict).usable,
        match_rate_at_wrong(b, strict).usable,
    )
