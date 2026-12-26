"""DeepLabCut's and SLEAP's usual measures on the final test, with the padding fixed.

usage: usual_measures.py RUN...   (from the repository, PYTHONPATH=src)

Pixel errors with and without a cutoff of 0.5, percentiles in body lengths (without
L12), the points called sure where both labellers say hidden, and how far the labellers
differ.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

k = {"__name__": "p"}
exec(
    Path("records/scripts/release/plain_score.py").read_text().split("for run in (")[0],
    k,
)
L = k["labels"]
G = (
    dict.fromkeys(k["LIGHTS"], "lights")
    | dict.fromkeys(k["HIPS"], "hips")
    | {"tailBase": "tail base", "tailTip": "tail tip"}
)
L = L[L.keypoint.isin(G) & ~L.recording.str.contains("L12")]
P = pd.concat([pd.read_csv(f"runs/rig_bodies/{b}/pairs.csv") for b in k["ns"]["FINAL"]])
P = P[P.keypoint.isin(G)]
P["g"] = P.keypoint.map(G)
hid = P[(P.state_a == "hidden") & (P.state_b == "hidden")][["image_id", "keypoint"]]
rows = []
h = []
for run in sys.argv[1:]:
    m = k["whole"](run, margin=False, place=True)
    b = L.merge(
        m[["image_id", "keypoint", "x", "y", "confidence"]],
        on=["image_id", "keypoint"],
        how="left",
        suffixes=("", "_m"),
    )
    b["px"] = np.hypot(b.x - b.x_m, b.y - b.y_m)
    b["bl"] = b.px / b.body_length
    b["g"] = b.keypoint.map(G)
    for g, d in b.groupby("g"):
        s = d[d.confidence >= 0.5]
        rows.append(
            dict(
                run=run,
                g=g,
                n=len(d),
                mean_px=d.px.mean(),
                rmse_px=(d.px**2).mean() ** 0.5,
                rmse_sure=(s.px**2).mean() ** 0.5,
                sure=len(s) / len(d),
                p50=d.bl.median(),
                p90=d.bl.quantile(0.9),
                p95=d.bl.quantile(0.95),
                p95sure=s.bl.quantile(0.95),
            )
        )
    q = hid.merge(
        m[["image_id", "keypoint", "confidence"]], on=["image_id", "keypoint"]
    )
    q["g"] = q.keypoint.map(G)
    h.append(
        (q.confidence >= 0.5).groupby(q.g).agg(["sum", "size"]).stack().rename(run)
    )
print(pd.DataFrame(rows).sort_values(["g", "run"]).round(3).to_string(index=False))
print("called sure where both labellers say hidden")
print(pd.concat(h, axis=1).T.to_string())

pl = P[(P.state_a == "placed") & (P.state_b == "placed")]
print("labellers")
print(
    (pl.a_b if pl.a_b.max() < 3 else pl.a_b / pl.body_length)
    .groupby(pl.g)
    .describe(percentiles=[0.5, 0.9, 0.95])
    .round(3)
)
print(
    P.groupby("g").apply(
        lambda d: pd.Series(
            {
                "both placed": (
                    (d.state_a == "placed") & (d.state_b == "placed")
                ).sum(),
                "of these agree": d.agree.sum(),
                "one only": ((d.state_a == "placed") != (d.state_b == "placed")).sum(),
                "both hidden": (
                    (d.state_a != "placed") & (d.state_b != "placed")
                ).sum(),
            }
        )
    )
)
