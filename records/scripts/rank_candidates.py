"""Give every burst frame the signals that suggest a hard case. Writes signals.parquet.

Lengths are relative to the median LED-to-tail-base distance of that video.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("runs/candidates")
SURE = 0.6  # close to the threshold chosen on the validation rats
BODY = ["tailBase", "spine1", "spine2", "hindJointL", "hindJointR"]

frames = pd.read_parquet(OUT / "frames.parquet").set_index("image_id")
tables = [pd.read_parquet(OUT / f"predictions_{e}.parquet") for e in (24, 12)]
wide = [t.pivot(index="image_id", columns="keypoint", values=["x", "y", "confidence"]).loc[frames.index] for t in tables]
first, other = wide
leds = np.hypot(first.x.greenLED - first.x.tailBase, first.y.greenLED - first.y.tailBase)
leds = leds.where((first.confidence[["greenLED", "tailBase"]] > SURE).all(axis=1))
size = leds.groupby(frames.video).quantile(0.9).reindex(frames.video).to_numpy()
box = tables[0].drop_duplicates("image_id").set_index("image_id").loc[frames.index]
size = np.where(np.isnan(size), box[["box_w", "box_h"]].max(axis=1) * 0.8, size)
out = frames.assign(size=size, box_score=box.box_score)
for k in ["greenLED", "redLED", "tailBase", "tailMid", "tailTip"]:
    c = first.confidence[k]
    step = np.hypot(first.x[k].groupby([frames.video, frames.burst]).diff(), first.y[k].groupby([frames.video, frames.burst]).diff()) / size
    sure = (c > SURE) & (c.groupby([frames.video, frames.burst]).shift() > SURE)
    out[f"conf_{k}"] = c
    out[f"jump_{k}"] = step.where(sure, 0).fillna(0)
    apart = np.hypot(first.x[k] - other.x[k], first.y[k] - other.y[k]) / size
    out[f"differ_{k}"] = apart.where((c > SURE) & (other.confidence[k] > SURE), 0).fillna(0)
out["conf_body"] = first.confidence[BODY].mean(axis=1)
out.reset_index().to_parquet(OUT / "signals.parquet")

signals = {
    "LED jumps >.25": (out.filter(regex="jump_.*LED") > 0.25).any(axis=1),
    "tail base jumps >.25": out.jump_tailBase > 0.25,
    "versions place an LED apart >.25": (out.filter(regex="differ_.*LED") > 0.25).any(axis=1),
    "versions place tail base apart >.25": out.differ_tailBase > 0.25,
    "one LED sure, other <.2": (out[["conf_greenLED", "conf_redLED"]].max(axis=1) > SURE) & (out[["conf_greenLED", "conf_redLED"]].min(axis=1) < 0.2),
    "both LEDs <.2": (out[["conf_greenLED", "conf_redLED"]] < 0.2).all(axis=1),
    "tail base <.2": out.conf_tailBase < 0.2,
    "no rat found (<.3)": ~(out.box_score > 0.3),
}
print(pd.DataFrame({k: {"frames": v.sum(), "videos": frames.video[v].nunique(), "rats": frames.animal[v].nunique(), **{e: v[frames.environment.fillna("?") == e].mean().round(3) for e in ("sleep-box", "fork-maze", "haight-left", "haight-right", "?")}} for k, v in signals.items()}).T.to_string())
