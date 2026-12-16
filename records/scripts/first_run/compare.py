import pandas as pd, numpy as np
from PIL import Image

S = "runs/scratch/"
from rat_pose.metrics import match_rate_at_wrong as M
from rat_pose.report import common_points

g = pd.read_parquet(S + "dive_gt24.parquet")
g6 = pd.read_parquet(S + "dive_gt6.parquet")
s = pd.read_parquet(S + "dive_scored.parquet")


def close(d):
    return (
        d[d.placed]
        .assign(c=lambda x: x.error <= 0.1)
        .groupby(["keypoint", "animal"])
        .c.mean()
        .groupby("keypoint")
        .mean()
    )


k = s[s.placed][["image_id", "keypoint"]]
v = g[g.split == "val"].merge(k, on=["image_id", "keypoint"])
t = g[g.split == "train"]
n = t.groupby("keypoint").size()
v6 = g6[g6.split == "val"].merge(k, on=["image_id", "keypoint"])
T = pd.DataFrame(
    {
        "val, finder box": close(s),
        "val, perfect box": close(v),
        "train, perfect box": close(t),
        "n train": n,
        "epoch6 val perfect": close(v6),
        "epoch6 train": close(g6[g6.split == "train"]),
    }
).round(2)
print(T.loc[close(s).index].to_string())
# same rig: train vs val
for e, ks in (("fork-maze", None), ("haight-right", None), ("sleep-box", None)):
    a = v[v.environment == e]
    b = t[t.environment == e]
    print(e)
    x = (
        pd.DataFrame(
            {
                "val": close(a),
                "train": close(b),
                "n": b.groupby("keypoint").size(),
                "rats": b.groupby("keypoint").animal.nunique(),
            }
        )
        .dropna(subset=["val"])
        .round(2)
    )
    print(x.T.to_string())
# brightness and size
I = pd.read_parquet("data/images.parquet")
P = pd.read_parquet("data/points.parquet")
P = P[P.state == "placed"]
B = P.groupby("image_id").agg(
    x0=("x", "min"), x1=("x", "max"), y0=("y", "min"), y1=("y", "max")
)
rows = []
for r in I[I.image_id.isin(g.image_id)].itertuples():
    b = B.loc[r.image_id]
    a = np.asarray(Image.open(r.path).convert("L"))
    c = a[
        max(int(b.y0) - 10, 0) : int(b.y1) + 10, max(int(b.x0) - 10, 0) : int(b.x1) + 10
    ]
    rows.append((r.image_id, np.median(c), max(b.x1 - b.x0, b.y1 - b.y0)))
f = pd.DataFrame(rows, columns=["image_id", "bright", "span"])
q = g[g.placed & g.keypoint.isin(["tailBase"])].merge(f, on="image_id")
led = P[P.keypoint.isin(["greenLED", "redLED"])].groupby("image_id")[["x", "y"]].mean()
tb = P[P.keypoint == "tailBase"].set_index("image_id")[["x", "y"]]
d = np.hypot(*(led - tb).dropna().to_numpy().T)
q = q.merge(
    pd.Series(d, index=(led - tb).dropna().index, name="len"),
    left_on="image_id",
    right_index=True,
)
from rat_pose.coco import body_lengths, estimate_body_length

L = body_lengths(I, pd.read_parquet("data/points.parquet"))
q = q.merge(I[["image_id", "width", "height"]], on="image_id")
q["full"] = [
    estimate_body_length(L, r.animal, r.environment, (r.width, r.height))
    for r in q.itertuples()
]
q["stretch"] = q.len / q.full
q["c"] = q.error <= 0.1
for col, bins in (
    ("bright", [-1, 5, 10, 20, 40, 80, 256]),
    ("stretch", [0, 0.4, 0.6, 0.8, 0.9, 3]),
    ("full", [0, 40, 60, 90, 150, 900]),
):
    print("tail base, perfect box, by", col)
    print(
        q.assign(b=pd.cut(q[col], bins))
        .groupby(["b", "split"], observed=True)
        .c.agg(["mean", "size"])
        .round(2)
        .unstack()
        .to_string()
    )
w = t[t.placed & (t.error > 0.25)]
print("train far", len(w), "of", t.placed.sum())
print(
    (w.groupby("keypoint").size() / t[t.placed].groupby("keypoint").size())
    .round(3)
    .dropna()
    .to_dict()
)
bad = {
    "0dc36dac0a0ed24dd8b273572238a0ef": ["greenLED"],
    "6bfe245c5f4aeee6d92d5645f0f0c3e3": ["greenLED"],
    "486a4bd5be31aa8d4960f6c9b02833ed": ["greenLED"],
}
x = s.copy()
m = pd.Series(False, index=x.index)
for i, ks in bad.items():
    m |= (x.image_id == i) & x.keypoint.isin(ks)
m |= (
    (x.keypoint == "earR")
    & (x.environment == "fork-maze")
    & (x.error.between(0.6, 0.7))
)
m |= (x.keypoint == "hindJointR") & (x.animal == "sc131") & x.error.between(0.255, 0.27)
print(
    "removed",
    m.sum(),
    "before",
    M(s).usable,
    "after",
    M(x[~m]).usable,
    "5%",
    M(x[~m], 0.05).usable,
)
q2 = s[~s.keypoint.isin(["tailTip", "nose"])]
y = x[~m & ~x.keypoint.isin(["tailTip", "nose"])]
print("core points", M(q2).usable, M(y).usable)
