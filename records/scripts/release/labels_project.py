"""Put the agreed labels of a batch into a DeepLabCut project, for ``rat-pose adapt``.

usage: labels_project.py BATCH PROJECT   (from the repository, PYTHONPATH=src)

Reads key.json and agreed.csv of runs/rig_bodies/BATCH (collect_pairs.py). The
recordings are listed under video_sets as in runs/tracks/final-recordings.txt.
"""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

batch, project = Path("runs/rig_bodies", sys.argv[1]), Path(sys.argv[2]).resolve()
listed = Path("runs/tracks/final-recordings.txt").read_text().splitlines()
films = {Path(line.split()[1]).stem: line.split()[1] for line in listed}
key = pd.DataFrame(json.loads((batch / "key.json").read_text()).values())
key = key.drop_duplicates("image_id").set_index("image_id")
labels = pd.read_csv(batch / "agreed.csv")
labels = labels[labels.state == "placed"].join(key[["recording", "frame"]], "image_id")
names = sorted(labels.keypoint.unique())
for recording, rows in labels.groupby("recording"):
    folder = project / "labeled-data" / recording
    folder.mkdir(parents=True)
    wide = rows.pivot(index="image_id", columns="keypoint", values=["x", "y"])
    index = []
    for image_id in wide.index:
        index.append(f"img{key.frame[image_id]:07}.png")
        shutil.copy(key.path[image_id], folder / index[-1])
    columns = pd.MultiIndex.from_product(
        [["agreed"], names, ["x", "y"]], names=["scorer", "bodyparts", "coords"]
    )
    order = [(axis, name) for name in names for axis in ("x", "y")]
    table = pd.DataFrame(
        wide.reindex(columns=order).to_numpy(),
        index=pd.MultiIndex.from_tuples(
            [("labeled-data", recording, i) for i in index]
        ),
        columns=columns,
    )
    table.to_csv(folder / "CollectedData_agreed.csv")
    table.to_hdf(folder / "CollectedData_agreed.h5", key="df_with_missing", mode="w")
    print(recording, len(table), "frames", int(table.notna().sum().sum() / 2), "points")
videos = {str(Path(films[r]).resolve()): {"crop": ""} for r in set(labels.recording)}
config = {"Task": project.name, "scorer": "agreed", "project_path": str(project)}
config |= {"video_sets": videos, "bodyparts": names, "multianimalproject": False}
(project / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
