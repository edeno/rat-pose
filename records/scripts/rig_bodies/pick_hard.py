"""Pick frames to label where the pose model has trouble with the body, without labels.

usage: pick_hard.py NAME SEED body=RIG:N,RIG:N... tail=RIG:N,...   (from the
       repository, PYTHONPATH=src:records/scripts/rig_bodies)

Uses the predictions of disagree.py, by two trainings of one recipe, in the frames where
both find the lights. A frame is taken for its body when the two put a hip or the tail
base more than a tenth of a body length apart, when one of them is unsure of one of
these points, or when the rat is doubled over (the tail base within half a body length
of the lights); for its tail when they part on the tail's middle or tip in the same way,
one of the two being sure, as a tail that neither is sure of is mostly out of sight.

Picks N frames of a rig at random among those, half from the clips where there are
enough, spread over the videos, in a clip at least five seconds apart. Left out: frames
of earlier batches, and the rats, days and splits kept for scoring. Prints how common
such frames are, and writes runs/rig_bodies/NAME-clips.csv for make_batch.py's pictures
option and NAME-dataset.csv for its ids option.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from split import held_out

from rat_pose.build import read_dataset
from rat_pose.coco import body_lengths, estimate_body_length

RUNS = ["body_without_back", "body_without_back_seed1"]
LIGHTS = ["greenLED", "redLED_C"]
BODY, TAIL = ["hindJointL", "hindJointR", "tailBase"], ["tailMid", "tailTip"]
FAR, SURE, BENT = 0.1, 0.5, 0.5
APART = 150  # frames of a clip, five seconds or more
SCORING = ["val", "test_new_animal"]
RAT = ["animal", "environment", "width", "height"]
root, seen, data = Path("runs/rig_bodies"), Path("runs/disagree"), Path("data-final")
images, points, _ = read_dataset(data)
lengths = body_lengths(images, points)
used = {
    frame["image_id"]
    for file in root.glob("*/key.json")
    for frame in json.loads(file.read_text()).values()
}


def trouble(which: str, frames: pd.DataFrame, runs: list[str]) -> pd.DataFrame:
    """The frames with x, y of the lights and whether body and tail give trouble."""
    made = [pd.read_parquet(seen / f"{which}-{run}.parquet") for run in runs]
    both = made[0].merge(made[1], on=["image_id", "keypoint"], validate="one_to_one")
    both["apart"] = np.hypot(both.x_x - both.x_y, both.y_x - both.y_y)
    both["least"] = both[["confidence_x", "confidence_y"]].min(axis=1)
    both["most"] = both[["confidence_x", "confidence_y"]].max(axis=1)
    both["x"], both["y"] = (both.x_x + both.x_y) / 2, (both.y_x + both.y_y) / 2
    wide = both.pivot(index="image_id", columns="keypoint")
    frames = frames[frames.index.isin(wide.index)]
    wide = wide.loc[frames.index]
    length = frames.groupby(RAT)["video"].transform(
        lambda rows: estimate_body_length(
            lengths, *(key := frames.loc[rows.index[0], RAT])[:2], tuple(key[2:])
        )
    )
    lit = (wide["least"][LIGHTS] >= SURE).all(axis=1)
    x, y = wide["x"][LIGHTS].mean(axis=1), wide["y"][LIGHTS].mean(axis=1)
    reach = np.hypot(wide["x"].tailBase - x, wide["y"].tailBase - y) / length
    apart = wide["apart"].div(length, axis=0) > FAR
    unsure, sure = wide["least"] < SURE, wide["most"] >= SURE
    body = (apart | unsure)[BODY].any(axis=1) | (reach < BENT)
    tail = ((apart | unsure) & sure)[TAIL].any(axis=1)
    # parted: both are sure of a body point and put it in two places
    parted, unsure = (apart & ~unsure)[BODY].any(axis=1), unsure[BODY].any(axis=1)
    trouble = {"body": body & lit, "tail": tail & lit}
    return frames.assign(x=x, y=y, **trouble, parted=parted, unsure=unsure)


def take(part: pd.DataFrame, n: int, before: list[dict]) -> list[dict]:
    """Up to n rows of a part, as few as possible from each video."""
    chosen: list[dict] = []
    for a_video in range(1, len(part) + 1):
        for row in part.itertuples():
            ours = [p for p in [*before, *chosen] if p["video"] == row.video]
            near = [abs(row.frame - p["frame"]) < APART for p in ours]
            again = row.Index in {p["image_id"] for p in ours}
            if len(chosen) == n:
                return chosen
            if len(ours) < a_video and not again and not (row.moving and any(near)):
                chosen.append({**row._asdict(), "image_id": row.Index})
    return chosen


if __name__ == "__main__":
    name, seed = sys.argv[1], int(sys.argv[2])
    rooms = images.groupby("video")[[*RAT, "split"]].first()
    clips = pd.read_parquet(seen / "clips.parquet").set_index("image_id")
    clips["file"] = [f"runs/mining/{video}.mp4" for video in clips.video]
    bent = pd.read_csv(root / "bent/train.csv")  # labelled already
    for file, frame in zip(bent.file, bent.frame, strict=True):
        clips = clips[(clips.file != file) | ((clips.frame - frame).abs() >= APART)]
    clips = clips.join(rooms, on="video").assign(moving=True)
    stills = images.assign(file=images.path, frame=0, moving=False)
    stills = stills[~stills.image_id.isin(used) & ~held_out(stills)].set_index(
        "image_id"
    )
    pool = []
    for which, frames in {"clips": clips, "dataset": stills}.items():
        table = trouble(which, frames[~frames.split.isin(SCORING)], RUNS)
        share = table.groupby("environment")[["body", "tail"]].mean().round(3)
        print(which, share.assign(n=table.groupby("environment").size()), sep="\n")
        pool.append(table)
    pool = pd.concat(pool).sample(frac=1, random_state=seed)
    pool = pool.astype(dict.fromkeys(["moving", "body", "tail"], bool))
    picked: list[dict] = []
    for text in sys.argv[3:]:
        kind, _, rigs = text.partition("=")
        for rig, n in (part.split(":") for part in rigs.split(",")):
            part = pool[(pool.environment == rig) & pool[kind]]
            new = take(part[part.moving], int(n) // 2, picked)
            new += take(part[~part.moving], int(n) - len(new), [*picked, *new])
            picked += [{**row, "why": kind} for row in new]
    table = pd.DataFrame(picked).rename(columns={"video": "recording"})
    columns = ["image_id", "file", "recording", "frame", "animal", "environment"]
    for moving, part in table.groupby("moving"):
        out = root / f"{name}-{'clips' if moving else 'dataset'}.csv"
        part[[*columns, "x", "y", "why"]].to_csv(out, index=False)
    shown = table.groupby(["why", "environment", "moving"])
    print(shown.agg({"frame": "size", "animal": "nunique", "recording": "nunique"}))
    print(len(table), "frames of", table.animal.nunique(), "rats")
