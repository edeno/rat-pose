"""Score the project as handed out on the fresh test, once.

usage: score_fresh.py OUT   (from the repository; OUT as in analyze_fresh.py)

A label is a point that two labellers placed within a tenth of a body length of each
other, at their mean. A point is right within a tenth of a body length at a confidence of
0.5 or more, and wrong if it is that sure and farther off. Prints by rat: right and wrong
points; the points sure where both labellers say hidden; and the error of the head's
position (the middle of the lights) and direction (from red to green), in frames where the
labellers agree on both lights and the model is sure of both.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NEAR, SURE = 0.1, 0.5
PARTS = {"greenLED": "lights", "redLED_C": "lights", "hindJointL": "hips"}
PARTS |= {"hindJointR": "hips", "tailBase": "tail base", "tailTip": "tail tip"}
PARTS |= {k: k for k in ("tailMid", "spine1", "spine2")} | dict.fromkeys(
    ("nose", "earL", "earR"), "nose and ears"
)
ORDER = "lights,tail base,hips,spine1,spine2,tailMid,tail tip,nose and ears".split(",")
root, out = Path("runs/rig_bodies"), Path(sys.argv[1])

pairs, facts = [], []
for batch in ("fresh-rings", "fresh-spots"):
    key = json.loads((root / batch / "key.json").read_text())
    facts.append(pd.DataFrame(key.values()).drop_duplicates("image_id"))
    pairs.append(pd.read_csv(root / batch / "pairs.csv"))
facts = pd.concat(facts).set_index("image_id")[["recording", "frame"]]
pairs = pd.concat(pairs).join(facts, on="image_id", validate="many_to_one")
made = []
for recording in facts.recording.unique():
    (file,) = out.glob(f"{recording}DLC*.h5")
    table = pd.read_hdf(file).droplevel("scorer", axis=1)
    rows = table.loc[sorted(facts.frame[facts.recording == recording])]
    rows = rows.stack("bodyparts", future_stack=True).reset_index()
    rows.columns = ["frame", "keypoint", "x", "y", "confidence"]
    made.append(rows.assign(recording=recording))
where = ["recording", "frame", "keypoint"]
both = pairs.merge(pd.concat(made), on=where, how="left", validate="one_to_one")
assert both.confidence.notna().all()
both["part"], both["sure"] = both.keypoint.map(PARTS), both.confidence >= SURE
both["label_x"] = (both.x_a + both.x_b) / 2
both["label_y"] = (both.y_a + both.y_b) / 2
both["off"] = np.hypot(both.x - both.label_x, both.y - both.label_y)
both["off"] /= both.body_length
both.to_csv(out / "scored.csv", index=False)


def table(rows: pd.Series, of: pd.Series) -> pd.DataFrame:
    """Counts by part and rat, as "rows of of"."""
    by = [both.part, both.animal]
    n = of.groupby(by).sum().unstack()
    k = (rows & of).groupby(by).sum().unstack()
    n["all"], k["all"] = n.sum(axis=1), k.sum(axis=1)
    return (k.astype(int).astype(str) + "/" + n.astype(int).astype(str)).loc[ORDER]


agree = both.agree.astype(bool)
hidden = (both.state_a == "hidden") & (both.state_b == "hidden")
print("right\n", table(both.sure & (both.off <= NEAR), agree).to_string())
print("sure and wrong\n", table(both.sure & (both.off > NEAR), agree).to_string())
print("sure, hidden for both labellers\n", table(both.sure, hidden).to_string())
part = both[agree].groupby("part").off
print(
    "error in body lengths\n", part.quantile([0.5, 0.95]).unstack().loc[ORDER].round(3)
)

lights = both[(both.part == "lights") & agree]
wide = lights.pivot(index=["animal", "image_id"], columns="keypoint")
wide = wide.dropna(subset=[("off", "greenLED"), ("off", "redLED_C")])
sure = wide.sure.all(axis=1)
xy = {k: wide[k].to_numpy(float) for k in ("x", "y", "label_x", "label_y")}
middle = (
    np.hypot(
        xy["x"].mean(1) - xy["label_x"].mean(1), xy["y"].mean(1) - xy["label_y"].mean(1)
    )
    / wide.body_length.greenLED
)
turn = [
    np.arctan2(xy[y] @ [1, -1], xy[x] @ [1, -1])
    for x, y in (("x", "y"), ("label_x", "label_y"))
]
turn = np.degrees(np.abs(np.angle(np.exp(1j * (turn[0] - turn[1])))))
head = pd.DataFrame({"sure of both": sure, "position": middle, "direction": turn})
print(f"head: both lights agreed in {len(head)} frames, model sure in {sure.sum()}")
print("position in body lengths, direction in degrees")
head = head[sure]
print(
    head[["position", "direction"]].quantile([0.5, 0.9, 0.95, 1]).round(3).to_string()
)
print(head.groupby("animal")[["position", "direction"]].median().round(3).to_string())
