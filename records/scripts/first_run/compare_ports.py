"""Is some part of the tracked rat at the port when its beam breaks? First ten minutes."""

import sys

import numpy as np
import pandas as pd

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "first"
P = "event:HaightRight_poke_"
VIDEOS = {
    "20250729_RS45_02_r1": (
        "RS4520250729_",
        ["event:din2", "event:din17", "event:din18"],
    ),
    "20251116_SC131_02_r1": (
        "SC13120251116_",
        [P + k for k in ("left", "right", "center", "handle")],
    ),
    "20260526_SC142_02_r1": (
        "SC14220260526_",
        [P + k for k in ("left", "right", "center", "handle")],
    ),
}
MERGE, NEAR = 0.5, 15  # s between breaks of one visit; px around the port
HEAD = ["nose", "greenLED", "redLED", "earL", "earR", "hoodBase"]
BODY = [
    *HEAD,
    "spine1",
    "spine2",
    "hindJointL",
    "hindJointR",
    "tailBase",
    "tailMid",
    "tailTip",
]
rng = np.random.default_rng(0)

for video, (name, ports) in VIDEOS.items():
    data = np.load(f"runs/sensors/{name}.npz")
    table = pd.read_parquet(f"runs/tracks/{FOLDER}/{video}.parquet")
    table = table[table.keypoint.isin(BODY)]
    wide = table.where(table.confidence >= 0.5).assign(
        image_id=table.image_id, keypoint=table.keypoint
    )
    xy = np.stack(
        [
            wide.pivot(index="image_id", columns="keypoint", values=v)[BODY].to_numpy()
            for v in "xy"
        ],
        axis=-1,
    )
    times = data[f"video:{video}.1.h264"][: len(xy)]
    led = xy[:, 1:3].mean(axis=1)
    body = np.nanmedian(np.hypot(*(led - xy[:, BODY.index("tailBase")]).T))
    print(f"== {video}: {len(xy)} frames, LEDs to tail base {body:.0f} px")
    for port in ports:
        if port not in data:
            print("  ", port, "no events")
            continue
        t, state = data[port].T
        on, off = t[state == 1], t[state == 0]
        on = on[(on > times[0]) & (on < times[-1])]
        if len(on) < 6:
            print(f"   {port[6:]}: {len(on)} breaks in this part")
            continue
        end = off[np.minimum(np.searchsorted(off, on), len(off) - 1)]
        new = np.r_[True, on[1:] - end[:-1] > MERGE]
        frame = np.clip(np.searchsorted(times, on[new] + 0.05), 0, len(xy) - 1)
        # the port is where body points gather most often, found from every other visit
        learn, test = frame[::2], frame[1::2]
        pool = xy[learn].reshape(-1, 2)
        pool = pool[np.isfinite(pool[:, 0])]
        owner = np.repeat(np.arange(len(learn)), len(BODY))[
            np.isfinite(xy[learn].reshape(-1, 2)[:, 0])
        ]
        close = np.hypot(*(pool[:, None] - pool[None]).transpose(2, 0, 1)) < NEAR
        score = [len(np.unique(owner[c])) for c in close]
        place = np.median(pool[close[np.argmax(score)]], axis=0)
        away = np.hypot(*(xy - place).transpose(2, 0, 1))
        nearest = np.nanmin(np.where(np.isfinite(away), away, np.inf), axis=1)
        which = np.argmin(np.where(np.isfinite(away[test]), away[test], np.inf), axis=1)
        head = np.mean([BODY[k] in HEAD for k in which])
        chance = np.mean(nearest[rng.integers(0, len(xy), 5000)] < 2 * NEAR)
        far = [int(f) for f in test if nearest[f] > 60]
        print(
            f"   {port[6:]}: {len(on)} breaks, {len(frame)} visits; port at {place.round()};"
            f" held-out visits {len(test)}: nearest point median {np.median(nearest[test]):.0f} px,"
            f" within {2 * NEAR} px {np.mean(nearest[test] < 2 * NEAR):.2f} (any time {chance:.2f}),"
            f" head nearest {head:.2f}, over 60 px at frames {far[:8]}"
        )
