"""Pick moments when a rat is doubled over, its rear beside or under its head.

usage: pick_bent.py   (from the repository, PYTHONPATH=src)

Writes runs/rig_bodies/bent/train.csv, chosen by eye from contact sheets of the
moments in the clips of runs/mining where the tail base lies within half a body length
of the lights or the hips within 0.4, and runs/rig_bodies/bent/score.csv, 12 moments
of a recording kept for scoring. Those are drawn at random, one an episode, from every
moment that any of five models takes for doubled over, so that no single model's idea
of the pose decides; none is within five seconds of a frame that people labelled, as
the models train on the lights of those. Columns: file, recording, frame, animal,
environment, and x and y, about where the lights are.
"""

from pathlib import Path

import numpy as np
import pandas as pd

CHOSEN = {  # clip in runs/mining: frames
    "20230606_sc38_2": [2354],
    "20230607_sc38_6": [882],
    "20230904_sc1001_6": [3666, 4455],
    "20231002_sc1002_6": [2575],
    "20241001_sc80_6": [1274, 2608, 3942],
    "20241111_sc85_6": [1375, 5700],
    "20250217_sc92_11": [5445],
    "20250217_sc92_7": [4542, 5906],
    "20250519_sc100_6": [1681, 2923, 4372, 5210],
    "20250616_sc104_2": [4026, 4223, 4479, 5005, 6297],
    "20250630_sc101_10": [285, 5889, 11295],
    "20250921_sc127_10": [310, 3805],
    "20250922_sc127_10": [2925, 4542],
    "20260413_sc144_8": [3897, 5778, 8497],
}
SCORED, SCORED_VIDEO = "20251116_SC131_02_r1", "20251116_sc131_2"
MODELS = ["haunch", "body", "body_seed1", "body_without_back"]
MODELS += ["body_without_back_seed1"]
SCORING, SEED = 12, 1
EDGE = 900  # frames left out at the start and end, when a person holds the rat
FAR = 150  # frames
out = Path("runs/rig_bodies/bent")
out.mkdir(exist_ok=True)


def near_lights(track: pd.DataFrame, frames: list[int]) -> pd.DataFrame:
    """The middle of the lights a track is sure of, one row a frame."""
    lights = track[track.keypoint.str.contains("LED") & (track.confidence >= 0.5)]
    return lights.groupby("image_id")[["x", "y"]].median().loc[frames].reset_index()


images = pd.read_parquet("data-final/images.parquet")
sources = pd.read_parquet("data-final/sources.parquet")
rooms = images.groupby("video").environment.first()
clips = pd.read_csv("runs/mining/videos.csv").set_index("video")
rows = [
    {
        "file": f"runs/mining/{clip}.mp4",
        "recording": Path(clips.file[clip]).name.split(".")[0],
        "frame": frame,
        "animal": clips.animal[clip],
        "environment": rooms[clip],
    }
    for clip, frames in CHOSEN.items()
    for frame in frames
]
train = pd.DataFrame(rows)
spots = [
    near_lights(pd.read_parquet(f"runs/mining/{clip}.parquet"), frames)
    for clip, frames in CHOSEN.items()
]
train[["x", "y"]] = pd.concat(spots)[["x", "y"]].to_numpy()

bent = []
for model in MODELS:
    track = pd.read_parquet(f"runs/tracks/{model}-with-release_vary/{SCORED}.parquet")
    sure = track[track.confidence >= 0.5]
    wide = sure.pivot(index="image_id", columns="keypoint", values=["x", "y"])
    lights = [wide[v][["greenLED", "redLED_C"]].mean(axis=1) for v in "xy"]
    hips = [wide[v][["hindJointL", "hindJointR"]].mean(axis=1) for v in "xy"]
    tail = np.hypot(wide.x.tailBase - lights[0], wide.y.tailBase - lights[1])
    hip = np.hypot(hips[0] - lights[0], hips[1] - lights[1])
    length = tail.quantile(0.75)
    bent.append((tail < 0.5 * length) | (hip < 0.4 * length))
bent = pd.concat(bent, axis=1).eq(True).any(axis=1)
frames = bent.index[bent].to_numpy()
frames = frames[(frames > EDGE) & (frames < bent.index.max() - EDGE)]
of_video = images.image_id[images.video == SCORED_VIDEO]
labelled = sources.image_name[sources.image_id.isin(of_video)].unique()
labelled = np.array([int(name[3:-4]) for name in labelled])
frames = frames[np.abs(frames[:, None] - labelled).min(axis=1) > FAR]
episodes = np.split(frames, np.flatnonzero(np.diff(frames) > FAR) + 1)
rng = np.random.default_rng(SEED)
picked = rng.choice(len(episodes), SCORING, replace=False)
score = pd.DataFrame(
    {
        "file": f"runs/tracks/first/{SCORED}.mp4",
        "recording": SCORED,
        "frame": sorted(int(rng.choice(episodes[e])) for e in picked),
        "animal": "sc131",
        "environment": rooms[SCORED_VIDEO],
    }
)
last = pd.read_parquet(f"runs/tracks/{MODELS[-1]}-with-release_vary/{SCORED}.parquet")
score[["x", "y"]] = near_lights(last, score.frame.tolist())[["x", "y"]]
print(len(frames), "moments in", len(episodes), "episodes;", score.frame.tolist())
print(train.groupby(["environment", "animal"]).size().to_string(), len(train))
train.to_csv(out / "train.csv", index=False)
score.to_csv(out / "score.csv", index=False)
