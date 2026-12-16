"""Shared model against the lab's per-rat models on whole videos, without hand labels.

uv run records/scripts/first_run/compare_lab.py FOLDER   # under runs/tracks
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {
    "redLED_C": "redLED",
    "hood base": "hoodBase",
    "hindlimbL": "hindJointL",
    "hindlimbR": "hindJointR",
}
PER_PIXEL = {
    "20250729_RS45_02_r1": 0.175,
    "20250804_RS45_02_r1": 0.175,
    "20251116_SC131_02_r1": 0.2648491658,
    "20260526_SC142_02_r1": 0.247561519,
}
BODY = {
    "20250729_RS45_02_r1": 138,
    "20250804_RS45_02_r1": 129,
    "20251116_SC131_02_r1": 77,
    "20260526_SC142_02_r1": 88,
}
SHOW = [
    "greenLED",
    "redLED",
    "tailBase",
    "hindJointL",
    "hindJointR",
    "hoodBase",
    "earL",
    "tailMid",
    "tailTip",
]


def lab_track(file):
    """Columns x, y, confidence by keypoint, indexed by video frame, in pixels."""
    video = file.stem.split("--")[0]
    t = pd.read_parquet(file)
    if "hindJointL" in set(t.keypoint):  # this model also has the other name as a paw
        t = t[~t.keypoint.str.startswith("hindlimb")]
    t = t.assign(
        keypoint=t.keypoint.replace(NAMES), frame=t.groupby("keypoint").cumcount()
    )
    final = file.with_name(f"{video}--final-video_frame_ind.npz")
    if final.exists():
        t["frame"] = np.load(final)["d"].astype(int)[t.frame]
    t[["x", "y"]] /= PER_PIXEL[video]
    return {
        v: t.pivot(index="frame", columns="keypoint", values=v)
        for v in ("x", "y", "confidence")
    }


def our_track(file):
    t = pd.read_parquet(file)
    return {
        v: t.pivot(index="image_id", columns="keypoint", values=v)
        for v in ("x", "y", "confidence")
    }


if __name__ == "__main__":
    folder = Path("runs/tracks") / sys.argv[1]
    for file in sorted(Path("runs/lab_tracks").glob("*.parquet")):
        video, model = file.stem.split("--")
        if not (folder / f"{video}.parquet").exists():
            continue
        lab, ours = lab_track(file), our_track(folder / f"{video}.parquet")
        n = len(ours["x"])
        index = lab["x"].index[(lab["x"].index > 900) & (lab["x"].index < n - 900)]
        rows = {}
        for k in [k for k in SHOW if k in lab["x"] and k in ours["x"]]:
            row, at = {}, {}
            for who, t, cut in (("lab", lab, 0.95), ("shared", ours, 0.6)):
                ok = t["confidence"][k].reindex(index) >= cut
                x, y = (t[v][k].reindex(index).where(ok) for v in "xy")
                row[f"{who} sure %"] = ok.mean() * 100
                row[f"{who} jumps/10k"] = (
                    np.hypot(x.diff(), y.diff()) / BODY[video] > 0.5
                ).mean() * 1e4
                at[who] = x, y
            apart = np.hypot(
                at["lab"][0] - at["shared"][0], at["lab"][1] - at["shared"][1]
            ).dropna()
            row["both sure %"] = len(apart) / len(index) * 100
            row["px apart, median"] = apart.median()
            row["within .10 %"] = (apart / BODY[video] <= 0.10).mean() * 100
            row["over .25 %"] = (apart / BODY[video] > 0.25).mean() * 100
            rows[k] = row
        print(
            f"== {video}  lab model {model}\n{pd.DataFrame(rows).T.round(1).to_string()}\n"
        )
