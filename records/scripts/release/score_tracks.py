"""Score the labelled frames of a rig from tracks of whole recordings, folder by folder.

usage: score_tracks.py ROOT RIG FOLDER...

Each FOLDER of ROOT/runs/tracks holds one parquet per recording (check_videos.sh). Only
recordings that every folder has are scored. A labelled image ``img01400.png`` is frame
1400 of its recording. The release model was trained on these frames: for it this shows
that tracking works, not how good it is.
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong, right_animal_rate
from rat_pose.report import common_points, score_run, summarize_at
from rat_pose.tracks import SURE

root, rig, folders = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
data = root / "data-final"
images, points, _ = read_dataset(data)
sources = pd.read_parquet(data / "sources.parquet")
images = images[images.environment == rig]
frame = sources.drop_duplicates("image_id").set_index("image_id").image_name
frame = frame.str.extract(r"(\d+)")[0].astype(int)
tracks = root / "runs/tracks"
images = images[
    [all((tracks / f / f"{v}.parquet").exists() for f in folders) for v in images.video]
]

pd.set_option("display.width", 200)
for folder in folders:
    made = []
    for video, part in images.groupby("video"):
        track = pd.read_parquet(tracks / folder / f"{video}.parquet")
        names = pd.Series(part.image_id.values, index=frame[part.image_id].values)
        track = track[track.image_id.isin(names.index)]
        made.append(track.assign(image_id=track.image_id.map(names)))
    made = pd.concat(made)
    with TemporaryDirectory() as copy:
        made.to_parquet(Path(copy) / "predictions.parquet")
        scored = common_points(
            score_run(Path(copy), data, images, hide_blanks=True, checked_leds=True)
        )
    print(
        f"\n{folder}: {images.animal.nunique()} rats, {images.video.nunique()} videos, "
        f"{scored.image_id.nunique()} frames, rat found in "
        f"{right_animal_rate(made, points, images):.1%}, usable with 5% wrong allowed "
        f"{match_rate_at_wrong(scored, 0.05).usable:.1%}"
    )
    print(summarize_at(scored, SURE).round(3).to_string(index=False))
