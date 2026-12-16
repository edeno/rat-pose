import pandas as pd, numpy as np
from PIL import Image, ImageDraw

S = "runs/scratch/"
I = pd.read_parquet("data/images.parquet").set_index("image_id")
P = pd.read_parquet("data/points.parquet")
P = P[P.state == "placed"]
Q = pd.read_parquet(
    "runs/shared/first/val/pose024_finder002/predictions.parquet"
).set_index(["image_id", "keypoint"])
s = pd.read_parquet(S + "dive_scored.parquet")
w = (
    s[s.wrong & (s.keypoint != "tailTip")]
    .sort_values("confidence", ascending=False)
    .drop_duplicates("image_id")
    .head(20)
)
W = 380
C = Image.new("RGB", (W * 5, W * 4))
for n, r in enumerate(w.itertuples()):
    i = I.loc[r.image_id]
    a = np.asarray(Image.open(i.path).convert("RGB")).astype(float)
    t = P[P.image_id == r.image_id].set_index("keypoint")
    q = Q.loc[(r.image_id, r.keypoint)]
    X = list(t.x) + [q.x]
    Y = list(t.y) + [q.y]
    h = max(max(X) - min(X), max(Y) - min(Y)) / 2 + 25
    cx, cy = (max(X) + min(X)) / 2, (max(Y) + min(Y)) / 2
    x0, y0 = int(max(cx - h, 0)), int(max(cy - h, 0))
    b = a[y0 : int(cy + h), x0 : int(cx + h)]
    b = np.clip(b / max(np.percentile(b, 99), 1), 0, 1) ** 0.5 * 255
    f = W / (2 * h)
    im = Image.fromarray(b.astype("uint8")).resize(
        (int(b.shape[1] * f), int(b.shape[0] * f)), 3
    )
    d = ImageDraw.Draw(im)
    if r.keypoint in t.index:
        u, v = (t.x[r.keypoint] - x0) * f, (t.y[r.keypoint] - y0) * f
        d.ellipse((u - 8, v - 8, u + 8, v + 8), outline="white", width=2)
    u, v = (q.x - x0) * f, (q.y - y0) * f
    d.ellipse((u - 6, v - 6, u + 6, v + 6), outline="magenta", width=2)
    d.text(
        (3, 3),
        f"{r.animal} {r.environment} {r.keypoint} {r.confidence:.2f} e{r.error:.2f}",
        fill="yellow",
    )
    C.paste(im, (n % 5 * W, n // 5 * W))
C.save(S + "wrong.png")
