"""Do the body points of whole-recording tracks behave like points on a rat?

usage: body_tracks.py FOLDER...      (from the repository, PYTHONPATH=src)

Each FOLDER of runs/tracks holds one parquet of raw tracks per recording
(check_videos.sh). Read are the recordings of release-recordings.txt that every folder
has. No labels of these recordings are used; the limits come from the haunch labels of
haunch-02.

Per recording and folder, writes runs/tracks/body_tracks.csv and prints:

found_KEYPOINT    percent of frames with the point at confidence 0.5 or more
leaps_KEYPOINT    steps of more than half a body length between two frames that both
                  have the point, per 10,000 such pairs
sides             percent of frames with the left hip right of the right one, looking
                  from the tail base to the lights (curled rats can do this truly)
width, reach      percent of frames with hips further apart, or a hip further from the
                  tail base, than in 99.5% of the labelled frames
along             median place of the hips' middle, lights (0) to tail base (1)

The frames that break a limit are listed in FOLDER/body_events.csv.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.tracks import JUMP, MAIN_LEDS, SURE, body_length

HIPS = ["hindJointL", "hindJointR"]
POINTS = ["spine1", "spine2", *HIPS, "tailBase", "tailMid", "tailTip"]
root = Path("runs/tracks")
folders = sys.argv[1:]


def measures(x: pd.DataFrame, y: pd.DataFrame, length) -> dict[str, pd.Series]:
    """Per frame: hip width and reach in body lengths, hip side, place along."""
    lights = x[MAIN_LEDS].mean(axis=1), y[MAIN_LEDS].mean(axis=1)
    ahead = lights[0] - x.tailBase, lights[1] - y.tailBase
    across = x.hindJointL - x.hindJointR, y.hindJointL - y.hindJointR
    middle = x[HIPS].mean(axis=1, skipna=False), y[HIPS].mean(axis=1, skipna=False)
    reach = [np.hypot(x[h] - x.tailBase, y[h] - y.tailBase) for h in HIPS]
    size2 = ahead[0] ** 2 + ahead[1] ** 2
    to_middle = middle[0] - x.tailBase, middle[1] - y.tailBase
    return {
        "width": np.hypot(*across) / length,
        "reach": pd.concat(reach, axis=1).max(axis=1) / length,
        # image y runs down, so left of the way ahead is a positive cross product here
        "side": across[0] * ahead[1] - across[1] * ahead[0],
        "along": 1 - (to_middle[0] * ahead[0] + to_middle[1] * ahead[1]) / size2,
    }


def labelled() -> pd.DataFrame:
    """The measures on the haunch labels, one row per frame."""
    from rat_pose.build import read_dataset

    ours = pd.read_csv("runs/rig_bodies/haunch-02/train_labels.csv")
    _, points, _ = read_dataset(Path("data-final"))
    people = points[(points.state == "placed") & points.image_id.isin(ours.image_id)]
    people = people[people.keypoint.isin([*MAIN_LEDS, "tailBase"])]
    both = pd.concat([ours, people]).drop_duplicates(["image_id", "keypoint"])
    x, y = (both.pivot(index="image_id", columns="keypoint", values=v) for v in "xy")
    length = ours.groupby("image_id").body_length.first().reindex(x.index)
    return pd.DataFrame(measures(x, y, length))


known = labelled()
limit = known[["width", "reach"]].quantile(0.995)
print("labelled frames:", known.notna().sum().to_dict())
print("limits:", limit.round(2).to_dict())
print("labels with the sides crossed:", int((known.side < 0).sum()))

known_videos = dict(map(str.split, open(root / "release-recordings.txt")))
names = [{f.stem for f in (root / folder).glob("*.parquet")} for folder in folders]
names.append(set(known_videos))
rows = []
for folder in folders:
    events = []
    for video in sorted(set.intersection(*names)):
        table = pd.read_parquet(root / folder / f"{video}.parquet")
        x, y, c = (
            table.pivot(index="image_id", columns="keypoint", values=v)
            for v in ("x", "y", "confidence")
        )
        x, y = x.where(c >= SURE), y.where(c >= SURE)
        film = cv2.VideoCapture(known_videos[video])
        size = [int(film.get(p)) for p in (3, 4)]
        length = body_length(x, y, size)
        row = {"video": video, "folder": folder, "frames": len(x)}
        for k in POINTS:
            step = np.hypot(x[k].diff(), y[k].diff()) / length
            row[f"found_{k}"] = x[k].notna().mean() * 100
            row[f"leaps_{k}"] = (step > JUMP).sum() / step.notna().sum() * 1e4
            events += [(video, i, f"leap {k}") for i in step.index[step > JUMP]]
        m = measures(x, y, length)
        wrong = {
            "sides": m["side"] < 0,
            "width": m["width"] > limit.width,
            "reach": m["reach"] > limit.reach,
        }
        for what, bad in wrong.items():
            row[what] = bad.sum() / m["side"].notna().sum() * 100
            events += [(video, i, what) for i in bad.index[bad]]
        row["along"] = m["along"].median()
        rows.append(row)
    events = pd.DataFrame(events, columns=["video", "frame", "what"])
    events.to_csv(root / folder / "body_events.csv", index=False)
made = pd.DataFrame(rows).sort_values(["video", "folder"])
made.to_csv(root / "body_tracks.csv", index=False)
print(made.set_index(["video", "folder"]).T.round(2).to_string())
