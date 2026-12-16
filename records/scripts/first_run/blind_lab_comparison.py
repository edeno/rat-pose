# blind: which of two tail base points is right? A/B assignment is random and saved apart
import sys, json, cv2, numpy as np, pandas as pd

sys.path.insert(0, "records/scripts/first_run")
from compare_lab import *

rng = np.random.default_rng(3)
T = []
key = {}
for video, model, n in (
    ("20250804_RS45_02_r1", "RS4520250804_openfield", 10),
    ("20251116_SC131_02_r1", "IHKA_run_SA", 10),
    ("20260526_SC142_02_r1", "IHKA_run_SC142_SA", 10),
):
    L, S = (
        lab_track(Path(f"runs/lab_tracks/{video}--{model}.parquet")),
        our_track(Path(f"runs/tracks/first/{video}.parquet")),
    )
    k = "tailBase"
    i = L["x"].index[(L["x"].index > 900) & (L["x"].index < len(S["x"]) - 900)]
    d = np.hypot(L["x"][k] - S["x"][k], L["y"][k] - S["y"][k]).reindex(i) / BODY[video]
    sure = (S["confidence"][k].reindex(i) >= 0.6) & (
        L["confidence"][k].reindex(i) >= (0.95 if "RS45" in video else 0.5)
    )
    c = i[(d > 0.25) & sure]
    print(video, "disagree", len(c), "of", int(sure.sum()))
    pick = []
    for f in rng.permutation(c):
        if all(abs(f - g) > 60 for g in pick):
            pick.append(f)
        if len(pick) == n:
            break
    film = cv2.VideoCapture(f"runs/tracks/first/{video}.mp4")
    for f in sorted(pick):
        film.set(1, int(f))
        im = film.read()[1]
        h = int(BODY[video] * 1.3)
        im = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_CONSTANT)
        cx, cy = int(S["x"].redLED[f]), int(S["y"].redLED[f])
        a = im[cy : cy + 2 * h, cx : cx + 2 * h]
        if a.shape[:2] != (2 * h, 2 * h):
            continue
        a = cv2.convertScaleAbs(
            cv2.resize(a, (360, 360), interpolation=cv2.INTER_CUBIC), alpha=2, beta=20
        )
        flip = bool(rng.integers(2))
        name = str(len(T))
        key[name] = dict(video=video, frame=int(f), A="shared" if flip else "lab")
        for w, t in (("A", S if flip else L), ("B", L if flip else S)):
            o = (
                int((t["x"][k][f] - cx + h) * 180 / h),
                int((t["y"][k][f] - cy + h) * 180 / h),
            )
            cv2.circle(a, o, 6, (255, 255, 0), 1)
            cv2.putText(a, w, (o[0] + 8, o[1] + 5), 0, 0.6, (255, 255, 0), 2)
        cv2.putText(a, name, (6, 22), 0, 0.7, (255, 255, 255), 2)
        T.append(a)
T += [np.zeros_like(T[0])] * (-len(T) % 6)
S_ = "runs/scratch/"
cv2.imwrite(
    S_ + "ab.png", np.vstack([np.hstack(T[i : i + 6]) for i in range(0, len(T), 6)])
)
json.dump(key, open(S_ + "ab.json", "w"))
