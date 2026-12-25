"""Gather the labels made with the settled definitions, for training and for scoring.

usage: haunch_labels.py NAME [BATCH...] [OPTION=VALUE...]   (from the repository,
       PYTHONPATH=src)

The hip is the haunch (docs/standard-points.md), where two labellers who were given no
place figure agree (collect_pairs.py). Writes in runs/rig_bodies/NAME:

- train_labels.csv, for train_shared.py --extra-labels: the agreed points of the
  training-side batches, without spine2 (those labellers put it further back than
  people do), and the first batch's points (one labeller, told where along the body),
  without its hips, which are at the flank. Of a batch in frames that people labelled
  in full, only the hips. Then the agreed points of each BATCH named, all made with the
  settled wording, where neither people nor an earlier batch labelled the point. The
  points of left_out.csv, found wrong afterwards, are not in it.
- held_frames.csv, for --without-frames: the frames of the batches kept for scoring,
  labelled yet or not.
- held_labels.csv: the agreed points of those frames so far, without spine2.

Options: data=FOLDER, the dataset (data-final); held=BATCH,BATCH, more batches kept for
scoring; without=POINT,POINT, points of the named batches to leave out.
"""

import json
import sys
from pathlib import Path

import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.training_data import until_redefined

TRAIN = ["std2-forkmaze-train", "std2-hex-train", "std2-sleep-train"]
HIPS_ONLY = ["std2-people-check"]  # training side, in frames that people labelled
HELD = ["std2-relabel", "std2-hex-held", "std2-sleep-held", "haunch-held-01"]
FIRST = "std-train-01"  # one labeller, told the place: hips at the flank
HIPS = ["hindJointL", "hindJointR"]
POINT = ["image_id", "keypoint"]
options = dict(arg.split("=", 1) for arg in sys.argv[2:] if "=" in arg)
named = [arg for arg in sys.argv[2:] if "=" not in arg]
HELD += [batch for batch in options.get("held", "").split(",") if batch]
root = Path("runs/rig_bodies")
out = root / sys.argv[1]
out.mkdir(exist_ok=True)


def without_wrong(table):
    wrong = pd.read_csv(Path(__file__).with_name("left_out.csv"))[POINT]
    return table[
        ~pd.MultiIndex.from_frame(table[POINT]).isin(pd.MultiIndex.from_frame(wrong))
    ]


def agreed(batches):
    tables = [pd.read_csv(root / b / "agreed.csv").assign(batch=b) for b in batches]
    return without_wrong(pd.concat(tables, ignore_index=True))


images, points, _ = read_dataset(Path(options.get("data", "data-final")))
split = images.set_index("image_id").split
hips = agreed(HIPS_ONLY)
train = pd.concat([agreed(TRAIN), hips[hips.keypoint.isin(HIPS)]], ignore_index=True)
train = train[train.keypoint != "spine2"]
first = pd.read_csv(root / FIRST / "labels.csv").assign(batch=FIRST)
first = first[(first.state == "placed") & ~first.keypoint.isin(HIPS)]
train = pd.concat([train, without_wrong(first)], ignore_index=True)
for batch in named:
    made = agreed([batch])
    made = made[~made.keypoint.isin(options.get("without", "").split(","))]
    known = pd.concat([until_redefined(points)[POINT], train[POINT]])
    new = ~pd.MultiIndex.from_frame(made[POINT]).isin(pd.MultiIndex.from_frame(known))
    print(f"{batch}: {new.sum()} of {len(made)} agreed points are new")
    train = pd.concat([train, made[new]], ignore_index=True)
held_frames = {
    frame["image_id"]
    for batch in HELD
    for frame in json.loads((root / batch / "key.json").read_text()).values()
}
held = agreed([batch for batch in HELD if (root / batch / "agreed.csv").exists()])
held = held[held.keypoint != "spine2"]
if train.duplicated(["image_id", "keypoint"]).any():
    raise ValueError("a training point is labelled twice")
if set(train.image_id) & held_frames:
    raise ValueError("a frame is both for training and for scoring")
train.to_csv(out / "train_labels.csv", index=False)
held.to_csv(out / "held_labels.csv", index=False)
pd.DataFrame({"image_id": sorted(held_frames)}).to_csv(
    out / "held_frames.csv", index=False
)
pd.set_option("display.width", 200)
for name, table in (("training", train), ("scoring", held)):
    print(name, table.image_id.nunique(), "frames")
    print(
        table.pivot_table(
            index="keypoint",
            columns="environment",
            values="x",
            aggfunc="size",
            fill_value=0,
        )
    )
    print(table.image_id.drop_duplicates().map(split).value_counts().to_dict())
