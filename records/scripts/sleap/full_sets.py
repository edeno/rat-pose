"""SLEAP label files from the frames whose six points are all judged.

usage: full_sets.py   (SLEAP's environment, from the repository, PYTHONPATH=src)

Writes runs/sleap/six_full, from every such frame of full-01/judged.csv, and
runs/sleap/six_before, the same without the frames of body-fill and body-fill-base, to
see what those labels bring. Both validate on the same frames: the rats of the
dataset's splits val and test_new_animal, which neither trains on. Also writes
runs/sleap/unseen.slp, the labelled pictures of the 13 rats of the final test.
"""

import json
from pathlib import Path

import pandas as pd
import sleap_io as sio

from rat_pose.build import read_dataset
from rat_pose.sleap.labels import to_labels
from rat_pose.sources import read_image

SIX = ["greenLED", "redLED_C", "tailBase", "tailTip", "hindJointL", "hindJointR"]
root, out = Path("runs/rig_bodies"), Path("runs/sleap")
images, _, _ = read_dataset(Path("data-next"))
judged = pd.read_csv(root / "full-01/judged.csv")
judged = judged[judged.keypoint.isin(SIX)]
count = judged.groupby("image_id").size()
seen = judged[judged.state == "placed"].image_id.unique()
images = images[images.image_id.isin(set(count.index[count == len(SIX)]) & set(seen))]
new = {
    frame["image_id"]
    for batch in ("body-fill", "body-fill-base")
    for frame in json.loads((root / batch / "key.json").read_text()).values()
}
is_val = images.split.isin(["val", "test_new_animal"])
for name, part in {
    "six_full": images[~is_val],
    "six_before": images[~is_val & ~images.image_id.isin(new)],
}.items():
    (out / name).mkdir(exist_ok=True)
    for split, frames in {"train": part, "val": images[is_val]}.items():
        frames.to_parquet(out / name / f"{split}.parquet")
        to_labels(frames, judged, SIX).save(str(out / name / f"{split}.slp"))
        print(name, split, len(frames), "frames", frames.animal.nunique(), "rats")

keys = [
    frame
    for batch in ("final-body", "final-rings", "final-rings-2")
    for frame in json.loads((root / batch / "key.json").read_text()).values()
]
unseen = pd.DataFrame(keys).drop_duplicates("image_id").reset_index(drop=True)
sizes = [read_image(Path(path)) for path in unseen.path]
unseen["width"], unseen["height"] = zip(
    *((size["width"], size["height"]) for size in sizes), strict=True
)
unseen["video"] = unseen.recording
unseen.to_parquet(out / "unseen.parquet")
skeleton = sio.Skeleton(list(SIX))
frames, videos = [], []
for _, part in unseen.groupby("recording"):
    video = sio.Video.from_filename(part.path.tolist())
    videos.append(video)
    frames += [sio.LabeledFrame(video, n, []) for n in range(len(part))]
sio.Labels(frames, videos=videos, skeletons=[skeleton]).save(str(out / "unseen.slp"))
print("unseen", len(unseen), "frames")
