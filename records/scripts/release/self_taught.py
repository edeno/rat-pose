"""Trial: teach the rat finder a new rig from the model's own tracks, without labels.

usage: self_taught.py RAT FRAMES [SEED] [pose] [one] [rig=RIG]

With ``pose`` the pose model is continued on the same frames as well (500 steps).
With ``one`` a single confident LED is enough, at a usual distance from the tail base,
for rats that carry one LED. RIG is fork-track unless given.

DeepLabCut's video adaptation retrains on the model's confident predictions. A finder
that is sure of a pump would teach itself the pump, so a frame is only kept where the
pose model confirms the rat: both LEDs and the tail base confident, the LEDs a
plausible distance apart. The tracks are those of the rat's first two fork-track
recordings (check_videos.sh with `final_both` and the finder `room`). Scored on the
rat's other videos, the rig's other rats (300 frames) and the validation rats.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.adaptation import adapt_finder, adapt_pose, mix_frames
from rat_pose.build import read_dataset
from rat_pose.coco import BEYOND_BODY, body_lengths, to_coco
from rat_pose.metrics import right_animal_rate
from rat_pose.predict import run_shared
from rat_pose.report import common_points, score_run, summarize_at
from rat_pose.scene import EmptyScene, save_with_scene, scene_images, spread_frames
from rat_pose.tracks import SURE
from rat_pose.train import saved_version
from rat_pose.training_data import finder_images, select_training

rat, frames = sys.argv[1], int(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
both, one = ("pose" in sys.argv[4:]), ("one" in sys.argv[4:])
place = next((a[4:] for a in sys.argv[4:] if a.startswith("rig=")), "fork-track")
STEPS, RATE, LED_SURE = 300, 3e-5, 0.9
R = Path("/path/to/rat-pose")
data, shared = R / "data-final", R / "runs/shared"
tracks = [R / "runs/tracks" / f for f in ("final_both-test", "final_both-with-room")]
images, points, _ = read_dataset(data)
rig = images[images.environment == place]
mine = rig[rig.animal == rat]
videos = sorted(mine.video.unique())[:2]
tests = {
    "own other videos": mine[~mine.video.isin(videos)],
    "rig's other rats": rig[rig.animal != rat].sample(
        300, random_state=0
    ),  # of that rig
    "validation rats": images[images.split == "val"],
}
config = shared / "final_both/pose/train/pytorch_config.yaml"
pose = saved_version(shared / "final_both/pose", 30)
finder = saved_version(shared / "room/detector", 10)
name = f"{rat}_pseudo{frames}_s{seed}" + "_one" * one + "_pose" * both
folder = R / "runs/finder_adapt" / name
lists = [tracks[0] / "fork-track.txt", R / "runs/tracks/release-check/jacob.txt"]
recordings = dict(
    line.split() for file in lists for line in file.read_text().splitlines()
)

folder.mkdir(parents=True)
(folder / "frames").mkdir()
(folder / "scene").mkdir()
new_images, new_points, confirmed_share = [], [], {}
for video in videos:
    file = next(
        t / f"{video}.parquet" for t in tracks if (t / f"{video}.parquet").exists()
    )
    track = pd.read_parquet(file)
    pictures = {}
    wide = track.pivot(
        index="image_id", columns="keypoint", values=["x", "y", "confidence"]
    )
    c = wide["confidence"]
    x, y = wide["x"], wide["y"]
    if one:
        green = c.greenLED >= c.redLED_C
        led_x, led_y = (
            x.greenLED.where(green, x.redLED_C),
            y.greenLED.where(green, y.redLED_C),
        )
        gap = np.hypot(led_x - x.tailBase, led_y - y.tailBase)
        sure = (c[["greenLED", "redLED_C"]].max(axis=1) >= LED_SURE) & (
            c.tailBase >= SURE
        )
    else:
        gap = np.hypot(x.greenLED - x.redLED_C, y.greenLED - y.redLED_C)
        sure = (
            (c.greenLED >= LED_SURE) & (c.redLED_C >= LED_SURE) & (c.tailBase >= SURE)
        )
    usual = gap[sure].median()
    sure &= gap.between(usual / 2, usual * 1.5)
    confirmed_share[video] = float(sure.mean())
    picked = set(
        sure[sure]
        .sample(min(frames // len(videos), int(sure.sum())), random_state=seed)
        .index
    )
    reader, number = cv2.VideoCapture(recordings[video]), 0
    while picked:
        ok, picture = reader.read()
        if not ok:
            raise SystemExit(f"{video} ended at frame {number} with {len(picked)} left")
        if number in picked:
            picked.discard(number)
            image_id = f"pseudo_{video}_{number}"
            path = folder / "frames" / f"{image_id}.png"
            cv2.imwrite(str(path), picture)
            pictures[image_id] = picture
            new_images.append(
                {
                    **mine.iloc[0].to_dict(),
                    "image_id": image_id,
                    "path": str(path),
                    "width": picture.shape[1],
                    "height": picture.shape[0],
                    "video": video,
                }
            )
            rows = track[(track.image_id == number) & (track.confidence >= SURE)]
            new_points.append(
                rows[["keypoint", "x", "y"]].assign(image_id=image_id, state="placed")
            )
        number += 1
    reader.release()
    if both:
        save_with_scene(
            pictures, folder / "scene", EmptyScene(spread_frames(recordings[video]))
        )
chosen, drafted = pd.DataFrame(new_images), pd.concat(new_points, ignore_index=True)
print(f"{name}: confirmed frames {confirmed_share}, {len(chosen)} taken", flush=True)
lengths = body_lengths(chosen, drafted) | body_lengths(select_training(images), points)
taught = finder_images(chosen, drafted[~drafted.keypoint.isin(BEYOND_BODY)])
coco = to_coco(taught, drafted, lengths, tail_room=True)
mixed = mix_frames(coco, None, STEPS, 0, seed=seed)
new_finder = adapt_finder(folder / "detector", mixed, config, finder, RATE, seed=seed)
if both:
    shown = chosen.assign(
        path=[str(folder / "scene" / f"{i}.png") for i in chosen.image_id]
    )
    entries = mix_frames(
        to_coco(shown, drafted, lengths, tail_room=True), None, 500, 0, seed=seed
    )
    pose = adapt_pose(folder / "pose", entries, config, pose, RATE, seed=seed)
for part, held in tests.items():
    out = folder / "after" / part.replace(" ", "_").replace("'", "")
    out.mkdir(parents=True)
    made = run_shared(scene_images(held, data), config, pose, new_finder, "cuda:0")
    made.to_parquet(out / "predictions.parquet")
    scored = common_points(score_run(out, data, held, hide_blanks=True))
    table = summarize_at(scored, SURE, draws=200).set_index("keypoint")
    show = [k for k in ("greenLED", "redLED_C", "tailBase", "all") if k in table.index]
    usable = " ".join(f"{k} {table.usable[k]:.3f}" for k in show)
    print(
        f"{name} after | {part}: {len(held)} frames, rat found "
        f"{right_animal_rate(made, points, held):.3f}, usable {usable}, "
        f"wrong {table.wrong['all']:.3f}",
        flush=True,
    )
