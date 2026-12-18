"""Cut a batch of hard moments and draft their points.

    CUDA_VISIBLE_DEVICES=N uv run records/scripts/hard_500/make_batch.py NAME SEED

The roomy shared model drafts first, then the lab's stored track where it is silent. (The
first batch, rear-01, used the lab's track first, then the tight model's stored track.)

Writes ``runs/checking/NAME/`` (pictures), ``NAME-draft.json`` and ``NAME-key.json``, and
saves the whole frames in ``data/added/``. The drafts still need a look by eye.
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pick_moments import best_lab

from rat_pose.drafting import choose_crop
from rat_pose.predict import run_shared
from rat_pose.sources import read_image

# what to pick, by the first word of the batch's name
MOMENTS = {
    "rear": "runs/mining/moments.csv",
    "light": "runs/mining/lights.csv",
    "wire": "records/scripts/hard_500/wires.csv",  # chosen by eye from wires.csv in mining
}
SHARES = {
    "rear": {
        "curled": 14,
        "jump": 10,
        "models differ": 9,
        "rear unsure": 7,
        "ordinary": 4,
    },
    "rear-05": {
        "curled": 22,
        "jump": 14,
        "models differ": 10,
        "rear unsure": 10,
        "ordinary": 4,
    },
    "light": {"covered": 22, "tilted": 12, "reflection": 18},
    "wire": {"wire": 58},
}
PER_RECORDING = 2
POINTS = ["greenLED", "redLED", "nose", "earL", "earR", "spine1", "spine2"]
POINTS += ["hindJointL", "hindJointR", "tailBase", "tailMid", "tailTip"]
LAB_SURE, OUR_SURE = 0.9, 0.6
MODEL, FINDER = "added_without_a", "room"  # practice_vary_room, practice_room to rear-03

name, seed = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(seed)
kind = name.split("-")[0]
moments = pd.read_csv(MOMENTS[kind], low_memory=False)
recordings = pd.read_csv("runs/mining/videos.csv").set_index("video").file
used = set()
for old in (f for k in MOMENTS for f in Path("runs/checking").glob(f"{k}-*-key.json")):
    used |= {(k["video"], k["frame"]) for k in json.loads(old.read_text()).values()}
taken = {}
chosen = []
for why, n in SHARES.get(name, SHARES[kind]).items():
    pool = moments[moments.why == why].sample(frac=1, random_state=seed)
    # rats first, then frames, so that one bad recording cannot fill the batch
    pool = pool.assign(turn=pool.groupby("video").cumcount()).sort_values(
        "turn", kind="stable"
    )
    got = 0
    for r in pool.itertuples():
        near = any(v == r.video and abs(f - r.frame) < 300 for v, f in used)
        if got == n or near or taken.get(r.video, 0) >= PER_RECORDING:
            continue
        taken[r.video] = taken.get(r.video, 0) + 1
        used.add((r.video, r.frame))
        chosen.append(r)
        got += 1

folder, added = Path("runs/checking") / name, Path("data/added")
folder.mkdir(parents=True)
added.mkdir(exist_ok=True)
pictures = []
for r in chosen:
    film = cv2.VideoCapture(f"runs/mining/{r.video}.mp4")
    film.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
    path = added / "new.png"
    cv2.imwrite(str(path), film.read()[1])
    image_id = hashlib.md5(path.read_bytes()).hexdigest()
    pictures.append(read_image(path.rename(added / f"{image_id}.png")))
shared = Path("runs/shared")
found = run_shared(
    pd.DataFrame(pictures).drop_duplicates("image_id"),
    shared / MODEL / "pose/train/pytorch_config.yaml",
    *(shared / MODEL / "pose/train").glob("*-030.pt"),
    *(shared / FINDER / "detector/train").glob("*-010.pt"),
    "cuda:0",
)
# ears are only drafted for rats whose ears people could see and label
points = pd.read_parquet("data/points.parquet", columns=["image_id", "keypoint"])
images = pd.read_parquet("data/images.parquet", columns=["image_id", "animal"])
ears = (
    points[points.keypoint == "earL"].merge(images, on="image_id").animal.value_counts()
)
draft, key = {}, {}
for number, (r, picture) in enumerate(zip(chosen, pictures, strict=True), start=1):
    image_id, path = picture["image_id"], picture["path"]
    ours = found[found.image_id == image_id].set_index("keypoint")
    lab_name, lab = best_lab(r.video)
    lab = None if lab is None else lab[lab.image_id == r.frame].set_index("keypoint")
    names = list(POINTS)
    if ours.confidence.redLED < 0.5 < ours.confidence.redLED_L:
        names[1:2] = ["redLED", "redLED_L", "redLED_R"]
    labels = {}
    for k in names:
        if k in ("earL", "earR") and ears.get(r.video.split("_")[1], 0) < 20:
            continue
        if ours.confidence[k] >= OUR_SURE:
            labels[k] = ("shared model", ours.x[k], ours.y[k], ours.confidence[k])
        elif lab is not None and k in lab.index and lab.confidence[k] >= LAB_SURE:
            labels[k] = ("lab model", lab.x[k], lab.y[k], lab.confidence[k])
    xy = np.array([v[1:3] for v in labels.values()])
    if len(xy) < 2:  # centre on the rat finder's box
        b = ours.iloc[0]
        xy = np.array([[b.box_x, b.box_y], [b.box_x + b.box_w, b.box_y + b.box_h]])
    crop = choose_crop(xy, r.body * 1.6, rng)
    title = f"{number:02}-{r.why.replace(' ', '-')}-{r.video.split('_')[1]}"
    crop.render(Image.open(path)).save(folder / f"{title}.png")
    draft[title] = {
        k: {
            "state": "placed",
            **dict(
                zip(
                    "xy",
                    map(float, crop.from_image(np.array([labels[k][1:3]]))[0]),
                    strict=True,
                )
            ),
            "confidence": float(labels[k][3]),
        }
        if k in labels
        else {"state": "hidden", "confidence": 0.5}
        for k in names
    }
    key[title] = {
        "image_id": image_id,
        "video": r.video,
        "recording": Path(recordings[r.video]).name.split(".")[0],
        "frame": int(r.frame),
        "why": r.why,
        "lab_track": lab_name,
        "model": MODEL,
        "from": {k: v[0] for k, v in labels.items()},
        "x": crop.x,
        "y": crop.y,
        "side": crop.side,
        "size": crop.size,
    }
Path(f"runs/checking/{name}-draft.json").write_text(
    json.dumps({"frames": draft}, indent=1)
)
Path(f"runs/checking/{name}-key.json").write_text(json.dumps(key, indent=1))
print(pd.DataFrame(key).T[["why", "video", "frame"]].to_string())
