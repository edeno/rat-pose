import pandas as pd, numpy as np
from pathlib import Path
from rat_pose.report import score_run, common_points
from rat_pose.metrics import match_rate_at_wrong as M, paired_difference

R = Path("runs/shared")
D = Path("data")
i = pd.read_parquet(D / "images.parquet")
v = i[i.split == "val"]


def g(r, p):
    return common_points(
        score_run(
            next((R / r / "val").glob(f"pose{p:03}_finder002*")), D, v, hide_blanks=True
        )
    )


o = {}
for p in (6, 12, 18, 24, 30):
    a, b = g("first", p), g("imagenet", p)
    ma, mb = M(a, 0.05), M(b, 0.05)
    d = paired_difference(a, ma.threshold, b, mb.threshold, n=1000).usable * 100
    print(
        p,
        "superanimal %.1f imagenet %.1f" % (ma.usable * 100, mb.usable * 100),
        "diff 95%%: %.1f to %.1f" % tuple(d.quantile([0.025, 0.975])),
        "strict %.1f %.1f" % (M(a).usable * 100, M(b).usable * 100),
    )
    for n, s in (("SA", a), ("IN", b)):
        o[f"{n}{p}"] = {k: M(x, 0.05).usable * 100 for k, x in s.groupby("keypoint")}
T = pd.DataFrame(o)
T["SA mean"] = T.filter(regex="^SA\\d").mean(axis=1)
T["IN mean"] = T.filter(regex="^IN\\d").mean(axis=1)
print(T.round(0).astype(int).to_string())
print(T[["SA mean", "IN mean"]].mean())
for r in ("first", "imagenet"):
    import re

    t = open(f"runs/{r}-pose.log").read().replace("\r", "\n")
    print(r, [x for x in re.findall(r"train loss ([\d.]+)", t)][::3])
