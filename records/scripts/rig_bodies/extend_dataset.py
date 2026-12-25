"""Add the pictures of labelled batches to a copy of the dataset; correct its labels.

usage: extend_dataset.py FROM TO BATCH...   (from the repository, PYTHONPATH=src)

Building the dataset again (rat_pose.build) reads the lab's projects as they are now, so
other labels could change with it. This starts from the tables of FROM instead: TO gets
the same rows, the corrections of label_corrections.csv, and the pictures of the batches
that make_batch.py cut from recordings, as training images we labelled ourselves. FROM's
images stay where they are; their copies with a scene channel are linked.

Of a batch's labels only the lights go in: placed where the two labellers agree
(agreed.csv), hidden where both call the light hidden. The body points come in as extra
labels at training (haunch_labels.py), as for frames that people labelled, since the
dataset's own hip labels mark another spot.
"""

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.build import correct_labels, load_corrections, read_dataset
from rat_pose.merge import video_name
from rat_pose.scene import EmptyScene, save_with_scene, spread_frames

LIGHTS = ["greenLED", "redLED_C"]
POINT = ["image_id", "keypoint"]
old, new, batches = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
root = Path("runs/rig_bodies")
images, points, _ = read_dataset(old)
before = points
points = correct_labels(points, load_corrections())
changed = before.merge(points, on=[*POINT, "x", "y"], how="outer", indicator=True)
print("corrections:", changed._merge.value_counts().to_dict())

(new / "with_scene").mkdir(parents=True, exist_ok=True)
rows, labels = [], []
wrong = pd.read_csv(Path(__file__).with_name("left_out.csv"))[POINT]
for batch in batches:
    key = pd.DataFrame(json.loads((root / batch / "key.json").read_text()).values())
    key = key.drop_duplicates("image_id")
    known = key.image_id.isin(images.image_id)
    print(batch, len(key), "pictures,", known.sum(), "of them in the dataset already")
    for recording, frames in key[~known].groupby("recording"):
        listed = "bent/train" if batch == "bent-train" else batch
        table = pd.read_csv(root / f"{listed}.csv")
        file = table.set_index("recording").file.loc[[recording]].iloc[0]
        scene = EmptyScene(spread_frames(Path(file)))
        pictures = {k.image_id: cv2.imread(k.path) for k in frames.itertuples()}
        save_with_scene(pictures, new / "with_scene", scene)
        name = video_name(recording)
        for k in frames.itertuples():
            height, width = pictures[k.image_id].shape[:2]
            rows.append(
                {
                    **{"image_id": k.image_id, "path": str(Path(k.path).resolve())},
                    **{"width": width, "height": height, "video": name},
                    **{"all_videos": [name], "project_count": 0, "source_projects": []},
                    **{"animal": k.animal, "environment": k.environment},
                    **{"view": "top", "split": "train"},
                }
            )
    pairs = pd.read_csv(root / batch / "pairs.csv")
    pairs = pairs[
        pairs.keypoint.isin(LIGHTS) & pairs.image_id.isin(key.image_id[~known])
    ]
    unseen = pairs[(pairs.state_a == "hidden") & (pairs.state_b == "hidden")][POINT]
    agreed = pd.read_csv(root / batch / "agreed.csv")
    agreed = agreed[agreed.keypoint.isin(LIGHTS) & agreed.image_id.isin(pairs.image_id)]
    labels += [agreed[[*POINT, "x", "y"]].assign(state="placed")]
    labels += [unseen.assign(state="hidden", x=np.nan, y=np.nan)]
added = pd.DataFrame(rows)
if added.image_id.duplicated().any():
    raise ValueError("a picture is in two batches")
made = pd.concat(labels, ignore_index=True).assign(
    labeler="claude", labeler_kind="claude", source_project="added", checked_by=""
)
made = made[
    ~pd.MultiIndex.from_frame(made[POINT]).isin(pd.MultiIndex.from_frame(wrong))
]
if made.duplicated(POINT).any():
    raise ValueError("a light is labelled twice")
images = pd.concat([images, added], ignore_index=True)
points = pd.concat([points, made[points.columns]], ignore_index=True)
images.to_parquet(new / "images.parquet")
points.to_parquet(new / "points.parquet")
for name in ("conflicts.csv", "report.csv", "sources.parquet", "epochs.parquet"):
    shutil.copy(old / name, new / name)
for file in (old / "with_scene").resolve().glob("*.png"):
    link = new / "with_scene" / file.name
    if not link.exists():
        link.symlink_to(file)
print(len(added), "pictures added,", len(images), "images")
print(made.groupby(["keypoint", "state"]).size().to_dict())
print(added.groupby("environment").size().to_dict())
