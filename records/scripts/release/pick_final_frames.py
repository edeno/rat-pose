"""Draw the frames to label of the final test's recordings.

usage: pick_final_frames.py   (from the repository, PYTHONPATH=src)

For each recording of runs/tracks/final-recordings.txt: 24 random frames for scoring and
10 more that are set aside, no two within five seconds, whether or not a model finds the
rat. The crop goes to the middle of the lights that the tracks of MODELS are sure of, or
of their sure body points. Where none is sure of anything, x and y stay empty: those are
looked at whole and filled in by hand (runs/rig_bodies/final/by_hand.csv, with columns
recording, frame, x, y; an empty place there says that no rat is in the picture, and
the frame is left out).

Writes runs/rig_bodies/final/score.csv and aside.csv, for the pictures option of
make_batch.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.tracks import body_length

SCORE, ASIDE, APART, SEED = 24, 10, 150, 5
MODELS = ["next-with-next_finder", "next_seed1-with-next_finder"]
MODELS += ["body_without_back-with-release_rear"]
LIGHTS = ["greenLED", "redLED_C"]
KNOWN = {  # rat: rig, and the body length of its rig where the tail base is too dark
    "fievel": ("fan-maze", 88),
    "pippin": ("fan-maze", 88),
    "remy": ("fan-maze", 88),
    "julio": ("spoke-maze", 98),
    "klein": ("spoke-maze", 98),
    "sc18": ("haight-both", None),
    "sc94": ("haight-both", None),
    "l12": ("l-maze", None),
    "l19": ("l-maze", None),
    "laurent": ("laurent-track", None),
    "fern": ("haight-both", None),
    "isaac": ("isaac-maze", 88),
    "shylu": ("hexmaze", None),
}
tracks, out = Path("runs/tracks"), Path("runs/rig_bodies/final")
out.mkdir(parents=True, exist_ok=True)
by_hand = out / "by_hand.csv"
hand = pd.read_csv(by_hand) if by_hand.exists() else pd.DataFrame()
rng = np.random.default_rng(SEED)
parts = []
for line in (tracks / "final-recordings.txt").read_text().splitlines():
    recording, file = line.split()
    files = [tracks / model / f"{recording}.parquet" for model in MODELS]
    seeds = rng.integers(2**32)  # drawn even if a track is missing, so frames stay
    if not all(f.exists() for f in files):
        print(f"{recording}: not tracked yet")
        continue
    made = pd.concat(pd.read_parquet(f) for f in files)
    animal = recording.split("_")[1].lower()
    rig, length = KNOWN[animal]
    if length is None:
        first = pd.read_parquet(files[0])
        first = first.where(first.confidence >= 0.5).dropna(subset=["x"])
        wide = first.pivot(index="image_id", columns="keypoint", values=["x", "y"])
        length = body_length(wide["x"], wide["y"], (0, 0))
        if not length:
            raise ValueError(f"{recording}: the tail base is hardly ever found")
    frames: list[int] = []
    for frame in np.random.default_rng(seeds).permutation(made.image_id.max() + 1):
        if all(abs(frame - other) >= APART for other in frames):
            frames.append(int(frame))
        if len(frames) == SCORE + ASIDE:
            break
    sure = made[(made.confidence >= 0.5) & made.image_id.isin(frames)]
    lights = sure[sure.keypoint.isin(LIGHTS)].groupby("image_id")[["x", "y"]].median()
    body = sure.groupby("image_id")[["x", "y"]].median()
    spot = lights.combine_first(body).reindex(frames)
    table = spot.reset_index(names="frame").assign(
        file=file, recording=recording, animal=animal, environment=rig
    )
    table["body_length"], table["score"] = length, np.arange(len(table)) < SCORE
    print(
        f"{recording}: length {length:.0f}, {len(frames)} frames, lights found in "
        f"{len(lights)}, anything in {len(body)}"
    )
    parts.append(table)
table = pd.concat(parts)
if len(hand):
    table = table.merge(
        hand, on=["recording", "frame"], how="left", suffixes=("", "_h")
    )
    table["x"], table["y"] = table.x.fillna(table.x_h), table.y.fillna(table.y_h)
    table = table.drop(columns=["x_h", "y_h"])
empty = table[table.x.isna()]
print("nobody sure:", empty[["recording", "frame", "score"]].to_string())
for part, keep in (("score", table.score), ("aside", ~table.score)):
    table[keep & table.x.notna()].to_csv(out / f"{part}.csv", index=False)
