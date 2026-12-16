import cv2, numpy as np, pandas as pd, sys

sys.path.insert(0, "records/scripts/first_run")
sys.argv = ["x", "first10"]
import compare_sensor as C

done = {
    ("SC131", 2328),
    ("SC131", 7720),
    ("SC131", 8070),
    ("RS45_0804", 8499),
    ("RS45_0804", 14573),
    ("RS45_0729", 8228),
    ("RS45_0729", 10088),
    ("RS45_0729", 11414),
}
W = 300
tiles = []
cnt = {}
for v in C.VIDEOS:
    d = pd.read_parquet(f"runs/sensors/turning_{v}.parquet").reset_index(drop=True)
    e = (d.led - d.sensor).abs()
    big = d[d.led.notna() & (e > 150) & d.sensor.notna()]
    if not len(big):
        continue
    ev = (pd.Series(big.index, index=big.index).diff() > 15).cumsum()
    cnt[v] = ev.nunique()
    t = pd.read_parquet(f"runs/tracks/first10/{v}.parquet").set_index(
        ["image_id", "keypoint"]
    )
    c = cv2.VideoCapture(f"runs/tracks/first10/{v}.mp4")
    for _, g in big.groupby(ev):
        a0, b0 = g.index[0], g.index[-1]
        tag = "SC131" if "SC131" in v else "RS45_" + v[4:8]
        if (tag, a0) in done:
            continue
        row = []
        for f in (a0 - 3, (a0 + b0) // 2, b0 + 3):
            c.set(1, int(f))
            _, im = c.read()
            p = t.loc[f]
            cx, cy = p.loc[["greenLED", "redLED"], ["x", "y"]].mean()
            h = 45
            im = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_CONSTANT)
            a = im[int(cy) : int(cy) + 2 * h, int(cx) : int(cx) + 2 * h]
            a = cv2.convertScaleAbs(
                cv2.resize(a, (W, W), interpolation=cv2.INTER_NEAREST),
                alpha=1.6,
                beta=15,
            )
            s = W / (2 * h)
            for k, col in (("greenLED", (0, 255, 0)), ("redLED", (0, 0, 255))):
                r = p.loc[k]
                u, w = int((r.x - int(cx) + h) * s), int((r.y - int(cy) + h) * s)
                cv2.circle(a, (u, w), 9, col, 2)
                cv2.putText(a, f"{r.confidence:.2f}", (u + 10, w), 0, 0.5, col, 1)
            cv2.putText(a, f"{tag} {f}", (5, 18), 0, 0.5, (255, 255, 255), 1)
            row.append(a)
        tiles.append(np.hstack(row))
print(cnt, len(tiles))
n = (len(tiles) + 1) // 2
tiles += [np.zeros_like(tiles[0])] * (2 * n - len(tiles))
cv2.imwrite(
    S := "runs/scratch/rest.png",
    np.vstack([np.hstack(tiles[2 * i : 2 * i + 2]) for i in range(n)]),
)
