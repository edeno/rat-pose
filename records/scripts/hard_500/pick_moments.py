"""Find moments where the rear or the tail is hard, in the clips of training rats.

Writes ``runs/mining/moments.csv``: one row per frame that could be labelled, with why.
Nothing is chosen here; see make_batch.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ALIGNED = Path("runs/lab_drafts/aligned")
BODY_POINTS = ["tailBase", "hindJointL", "hindJointR"]
CURLED = 0.4  # hips to red LED, in lengths from LEDs to tail base


def wide(t, value):
    return t.pivot(index="image_id", columns="keypoint", values=value)


def best_lab(video):
    """The lab's track with the most points, with hips under our names."""
    found = []
    for file in ALIGNED.glob(f"{video}--*.parquet"):
        t = pd.read_parquet(file)
        names = set(t.keypoint)
        if "hindJointL" in names:
            t = t[~t.keypoint.str.startswith("hindlimb")]
        else:
            t = t.assign(keypoint=t.keypoint.str.replace("hindlimb", "hindJoint"))
        found.append((t.keypoint.nunique(), file.stem, t))
    if not found:
        return None, None
    _, name, t = max(found, key=lambda f: f[:2])
    return name, t


if __name__ == "__main__":
    videos = pd.read_csv("runs/mining/videos.csv").set_index("video")
    rows, summary = [], []
    for video in videos.index:
        file = Path(f"runs/mining/{video}.parquet")
        if not file.exists():
            continue
        t = pd.read_parquet(file)
        x, y, c = (wide(t, v) for v in ("x", "y", "confidence"))
        leds = (
            ["greenLED", "redLED"]
            if c.redLED.median() > 0.5
            else ["redLED_L", "redLED_R"]
        )
        sx, sy = x.where(c >= 0.5), y.where(c >= 0.5)
        hx, hy = sx[leds].mean(axis=1), sy[leds].mean(axis=1)
        length = np.hypot(sx.tailBase - hx, sy.tailBase - hy)
        body = length.quantile(0.75)
        if not np.isfinite(body):
            summary.append((video, None, 0, 0, 0, 0))
            continue
        step = np.hypot(sx.tailBase.diff(), sy.tailBase.diff()) / body
        jump = (step > 0.5).rolling(9, center=True, min_periods=1).max() > 0
        hips = [np.hypot(sx[h] - hx, sy[h] - hy) for h in BODY_POINTS[1:]]
        reach = (
            pd.concat(hips, axis=1)
            .mean(axis=1)
            .rolling(15, center=True, min_periods=3)
            .median()
            / body
        )
        curled = reach < CURLED
        name, lab = best_lab(video)
        apart = pd.DataFrame(False, index=x.index, columns=BODY_POINTS)
        if lab is not None and "tailBase" in set(lab.keypoint):
            lx, ly, lc = (
                wide(lab, v).reindex(x.index) for v in ("x", "y", "confidence")
            )
            for k in [k for k in BODY_POINTS if k in lx]:
                d = np.hypot(lx[k] - sx[k], ly[k] - sy[k]) / body
                apart[k] = (d > 0.25) & (lc[k] >= 0.9)
        disagree = apart.any(axis=1)
        unsure = c.tailBase < 0.5
        seen = hx.notna()
        why = pd.Series("", index=x.index)
        for label, where in (
            ("ordinary", seen),
            ("rear unsure", seen & unsure),
            ("models differ", seen & disagree),
            ("jump", seen & jump),
            ("curled", seen & curled & (jump | disagree | unsure)),
        ):
            why[where] = label
        d = pd.DataFrame(
            {
                "video": video,
                "frame": x.index,
                "why": why,
                "body": body,
                "reach": reach,
                "lab": name,
            }
        )
        rows.append(d[d.why != ""])
        summary.append(
            (
                video,
                round(body),
                *(
                    int((why == w).sum())
                    for w in ("curled", "jump", "models differ", "rear unsure")
                ),
            )
        )
    pd.concat(rows).to_csv("runs/mining/moments.csv", index=False)
    s = pd.DataFrame(
        summary, columns=["video", "body", "curled", "jump", "differ", "unsure"]
    )
    print(
        s.merge(videos[["kind"]], left_on="video", right_index=True).to_string(
            index=False
        )
    )
