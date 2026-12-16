import pandas as pd, numpy as np
from pathlib import Path
from PIL import Image
from rat_pose.report import score_run, common_points
from rat_pose.metrics import match_rate_at_wrong as M

pd.set_option("display.width", 220)
D = Path("data")
I = pd.read_parquet(D / "images.parquet")
P = pd.read_parquet(D / "points.parquet")
v = I[I.split == "val"]
F = Path("runs/shared/first/val/pose024_finder002")
s = common_points(score_run(F, D, v, hide_blanks=True))
t1, t5 = M(s).threshold, M(s, 0.05).threshold
print("rows", len(s), "thresholds", t1, t5, s.columns.tolist())
# per group
s["close"] = s.error <= 0.1
s["mid"] = (s.error > 0.1) & (s.error <= 0.25)
s["far"] = s.placed & (s.error > 0.25)
s["lost"] = s.placed & s.error.isna()
g = s[s.placed].groupby(["animal", "environment", "keypoint"], dropna=False)
T = g.agg(
    n=("close", "size"),
    close=("close", "mean"),
    mid=("mid", "mean"),
    far=("far", "mean"),
    med=("error", "median"),
    conf=("confidence", "median"),
).round(2)
tr = I[I.split == "train"]
lab = P[(P.state == "placed") & P.image_id.isin(tr.image_id)].merge(
    tr[["image_id", "environment", "animal"]], on="image_id"
)
n = lab.groupby(["environment", "keypoint"]).image_id.size().rename("train_labels")
nr = lab.groupby(["environment", "keypoint"]).animal.nunique().rename("train_rats")
print(
    T.reset_index()
    .merge(n.reset_index(), how="left")
    .merge(nr.reset_index(), how="left")
    .to_string()
)
# who causes the wrongs that set the 1% threshold
w = s[s.wrong].sort_values("confidence", ascending=False)
print("wrong above t5", (w.confidence > t5).sum())
print(
    w[w.confidence > t5]
    .groupby(["keypoint", "animal", "environment", "placed"])
    .size()
    .sort_values(ascending=False)
    .head(25)
    .to_string()
)
print("top 25 confident wrong")
print(
    w.head(25)[
        [
            "image_id",
            "animal",
            "environment",
            "keypoint",
            "placed",
            "error",
            "confidence",
        ]
    ]
    .round(2)
    .to_string()
)
for drop in (["tailTip"], ["nose"], ["tailTip", "nose"]):
    q = s[~s.keypoint.isin(drop)]
    print("without", drop, round(M(q).usable, 3), round(M(q, 0.05).usable, 3))
print("calibration")
q = s[s.placed & s.error.notna()]
print(
    q.assign(b=pd.cut(q.confidence, [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1]))
    .groupby(["b", q.keypoint.isin(["greenLED", "redLED"])], observed=True)
    .agg(n=("close", "size"), close=("close", "mean"), far=("far", "mean"))
    .round(2)
    .unstack()
    .to_string()
)
# LR swap
pr = pd.read_parquet(F / "predictions.parquet").pivot(
    index="image_id", columns="keypoint", values=["x", "y"]
)
tw = P[(P.state == "placed") & P.image_id.isin(v.image_id)].pivot(
    index="image_id", columns="keypoint", values=["x", "y"]
)
pr = pr.loc[tw.index]
for a, b in (("earL", "earR"), ("hindJointL", "hindJointR")):
    d = lambda i, j: np.hypot(pr.x[i] - tw.x[j], pr.y[i] - tw.y[j])
    ok = tw.x[a].notna() & tw.x[b].notna()
    print(
        a,
        b,
        "swapped",
        ((d(a, b) + d(b, a)) < (d(a, a) + d(b, b)))[ok].sum(),
        "of",
        ok.sum(),
    )
s.to_parquet("runs/scratch/dive_scored.parquet")
