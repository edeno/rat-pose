"""Put all body labels of the settled definitions together, with the points called hidden.

usage: full_labels.py NAME   (from the repository, PYTHONPATH=src)

Takes next-01/train_labels.csv with the hidden marks of the rounds behind it (both
labellers hidden, or the one of std-train-01, whose hips do not count), and body-fill and
body-fill-base (collect_fill.py). Of the latter a point is left out, as if nobody had
judged it, if it was placed more than FAR body lengths from the model's sure point, if it
was called hidden where the model is at SEEN or more, or if it is in ON_BAR. Writes in
runs/rig_bodies/NAME: train_labels.csv, the placed points, for train_shared.py
--extra-labels, and judged.csv, all points with their state, for SLEAP, which learns only
from frames with every point judged; held_frames.csv is next-01's. Prints how many frames
are complete.
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.training_data import until_redefined

FAR, SEEN = 0.15, 0.8
ON_BAR = {("body-fill", 64, "tailMid"), ("body-fill", 14, "hindJointL")}
ON_BAR |= {("body-fill", 14, "hindJointR")}
HIPS = ["hindJointL", "hindJointR"]
POINT = ["image_id", "keypoint"]
LIGHTS = ["greenLED", "redLED_C"]
SIX = [*LIGHTS, "tailBase", "tailTip", *HIPS]
root = Path("runs/rig_bodies")
images, points, _ = read_dataset(Path("data-next"))


def without(table: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """The rows whose point ``known`` lacks."""
    pairs = pd.MultiIndex.from_frame(known[POINT])
    return table[~pd.MultiIndex.from_frame(table[POINT]).isin(pairs)]


earlier = pd.read_csv(root / "next-01/train_labels.csv")
people = until_redefined(points[points.state == "placed"])
hidden = []
for batch in earlier.batch.unique():
    file = root / batch / "pairs.csv"
    if file.exists():
        pairs = pd.read_csv(file)
        both = (pairs.state_a == "hidden") & (pairs.state_b == "hidden")
        hidden.append(pairs[both][POINT])
    else:
        lone = pd.read_csv(root / batch / "labels.csv")
        lone = lone[(lone.state == "hidden") & ~lone.keypoint.isin(HIPS)]
        hidden.append(lone[POINT])
hidden = pd.concat(hidden).drop_duplicates()
held = pd.read_csv(root / "next-01/held_frames.csv")
hidden = hidden[hidden.image_id.isin(set(images.image_id) - set(held.image_id))]

files = {b: root / b / "labels.csv" for b in ("body-fill", "body-fill-base")}
new = pd.concat(
    [pd.read_csv(f).assign(batch=b) for b, f in files.items()], ignore_index=True
)
placed = new.state == "placed"
far = placed & (new.c_model >= 0.5) & (new.apart > FAR)
seen = ~placed & (new.c_model >= SEEN)
rows = zip(new.batch, new.number, new.keypoint, strict=True)
bar = pd.Series([row in ON_BAR for row in rows], index=new.index)
print(
    f"left out: {far.sum()} far, {seen.sum()} hidden but seen, {bar.sum()} on the bar"
)
new = new[~far & ~seen & ~bar]

made = without(new[new.state == "placed"], pd.concat([people[POINT], earlier[POINT]]))
train = pd.concat([earlier, made[made.columns.intersection(earlier.columns)]])
if train.duplicated(POINT).any():
    raise ValueError("a point is labelled twice")
unseen = pd.concat([hidden, new[new.state == "hidden"][POINT]]).drop_duplicates()
unseen = without(without(unseen, people), train).assign(state="hidden")
body = people[people.image_id.isin({*train.image_id, *unseen.image_id})]
judged = pd.concat([body, train.assign(state="placed"), unseen], ignore_index=True)
judged = judged[[*POINT, "state", "x", "y"]]
if judged.duplicated(POINT).any():
    raise ValueError("a point is judged twice")
if set(judged.image_id) & set(held.image_id):
    raise ValueError("a frame is both for training and for scoring")

out = root / sys.argv[1]
out.mkdir()
train.to_csv(out / "train_labels.csv", index=False)
judged.to_csv(out / "judged.csv", index=False)
shutil.copy(root / "next-01/held_frames.csv", out)
print(f"{len(train)} placed points in {train.image_id.nunique()} frames;", end=" ")
print(f"before {len(earlier)} in {earlier.image_id.nunique()}")
about = images.set_index("image_id")
for name, wanted in {
    "six": SIX,
    "nine": [*SIX, "spine1", "spine2", "tailMid"],
}.items():
    count = judged[judged.keypoint.isin(wanted)].groupby("image_id").size()
    ids = count.index[count == len(wanted)]
    some = about.loc[ids]
    print(f"{name} points all judged: {len(ids)} frames, {some.animal.nunique()} rats")
    print("  ", some.environment.fillna("none").value_counts().to_dict())
