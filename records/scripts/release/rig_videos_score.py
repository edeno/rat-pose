"""Score the labelled frames of a test rig from tracks of the whole recordings.

usage: rig_videos_score.py ROOT RUN RIG

Tracking follows the moving rat through a recording, where the test scores take the
finder's best box in each labelled frame alone. This scores the same labelled frames
both ways: from the tracks in ROOT/runs/tracks/RUN-test (rig_videos.sh), and from the
predictions of scripts/score_test.py. A labelled image ``img01400.png`` is frame 1400 of
its recording.
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.metrics import match_rate_at_wrong, right_animal_rate
from rat_pose.report import common_points, score_run, summarize_at
from rat_pose.tracks import SURE

root, run, rig = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
data = root / "data-final"
images, points, _ = read_dataset(data)
sources = pd.read_parquet(data / "sources.parquet")
images = images[images.environment == rig]
frame = sources.drop_duplicates("image_id").set_index("image_id").image_name
frame = frame.str.extract(r"(\d+)")[0].astype(int)

tracked = []
for video, part in images.groupby("video"):
    file = root / "runs/tracks" / f"{run}-test" / f"{video}.parquet"
    if not file.exists():
        continue
    track = pd.read_parquet(file)
    names = pd.Series(part.image_id.values, index=frame[part.image_id].values)
    track = track[track.image_id.isin(names.index)]
    tracked.append(track.assign(image_id=track.image_id.map(names)))
tracked = pd.concat(tracked)
images = images[images.image_id.isin(tracked.image_id)]
alone = pd.read_parquet(
    root / "runs/shared" / run / "test/pose030_finder010_room/predictions.parquet"
)
alone = alone[alone.image_id.isin(images.image_id)]

pd.set_option("display.width", 200)
for name, made in {"each frame alone": alone, "tracked": tracked}.items():
    with TemporaryDirectory() as copy:
        made.to_parquet(Path(copy) / "predictions.parquet")
        scored = common_points(
            score_run(Path(copy), data, images, hide_blanks=True, checked_leds=True)
        )
    print(
        f"\n{name}: {images.animal.nunique()} rats, {images.video.nunique()} videos, "
        f"{scored.image_id.nunique()} frames, rat found in "
        f"{right_animal_rate(made, points, images):.1%}, usable with 5% wrong allowed "
        f"{match_rate_at_wrong(scored, 0.05).usable:.1%}"
    )
    print(summarize_at(scored, SURE).round(3).to_string(index=False))
