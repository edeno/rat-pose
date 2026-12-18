"""Trial: choose between the finder's five best boxes by the empty scene.

usage: box_choice.py   (saves the boxes in runs/box_choice, then prints the rates)

A pump or cable that never moves is part of a video's empty scene, a rat that moves is
not. Each box is given the mean of the difference-from-scene picture inside it.
"""

from pathlib import Path

import cv2
import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.predict import open_runners
from rat_pose.scene import scene_images
from rat_pose.train import saved_version

R = Path("/path/to/rat-pose")
data, shared = R / "data-final", R / "runs/shared"
out = R / "runs/box_choice/boxes.parquet"
images, points, _ = read_dataset(data)
images = images[images.split.isin(["val", "test_new_animal", "test_new_rig"])]

if not out.exists():
    _, finder, _ = open_runners(
        shared / "final_both/pose/train/pytorch_config.yaml",
        saved_version(shared / "final_both/pose", 30),
        saved_version(shared / "room/detector", 10),
        "cuda:0",
        batch_size=1,
        boxes=5,
    )
    with_scene = scene_images(images, data).set_index("image_id").path
    rows = []
    found = finder.inference(images=images.path.tolist())
    for image_id, one in zip(images.image_id, found, strict=True):
        moved = cv2.imread(with_scene[image_id], cv2.IMREAD_UNCHANGED)[..., 3]
        for rank, (box, score) in enumerate(
            zip(one["bboxes"], one["bbox_scores"], strict=True)
        ):
            x, y, w, h = (max(int(round(v)), 0) for v in box)
            part = moved[y : y + max(h, 1), x : x + max(w, 1)]
            rows.append(
                (
                    image_id,
                    rank,
                    *box,
                    score,
                    part.mean() if part.size else 0.0,
                    (part > 20).mean() if part.size else 0.0,
                    bool(moved.any()),
                )
            )
    names = [
        "image_id",
        "rank",
        "x",
        "y",
        "w",
        "h",
        "score",
        "moved",
        "moved_share",
        "scene_known",
    ]
    pd.DataFrame(rows, columns=names).to_parquet(out)

b = pd.read_parquet(out)
placed = points[(points.state == "placed") & points.image_id.isin(images.image_id)]
middle = (
    placed.groupby("image_id")[["x", "y"]].mean().rename(columns={"x": "mx", "y": "my"})
)
b = b.join(middle, on="image_id", how="inner")
b["holds"] = b.mx.between(b.x, b.x + b.w) & b.my.between(b.y, b.y + b.h)
info = images.set_index("image_id")[["animal", "environment", "split"]]


def rate(chosen: pd.Series) -> pd.Series:
    """Share of images whose chosen box holds the rat, per rat, then averaged."""
    held = (
        b.loc[chosen.values]
        .set_index("image_id")
        .holds.reindex(middle.index, fill_value=False)
    )
    t = info.join(held, how="inner")
    group = t.split.where(t.split != "test_new_rig", t.environment)
    return t.groupby([group, "animal"]).holds.mean().groupby(level=0).mean()


g = b.groupby("image_id")
top = g.moved.transform("max")
rules = {"best score": g.score.idxmax()}
for e in (2, 5, 10):
    for k in (1, 2):
        rules[f"score x moved^{k}, floor {e}"] = (
            (b.score * ((b.moved + e) / (top + e)) ** k).groupby(b.image_id).idxmax()
        )
rules["most moved"] = g.moved.idxmax()
table = pd.DataFrame({name: rate(chosen) for name, chosen in rules.items()}).T
any_box = info.join(g.holds.any().reindex(middle.index, fill_value=False), how="inner")
group = any_box.split.where(any_box.split != "test_new_rig", any_box.environment)
table.loc["any of the five"] = (
    any_box.groupby([group, "animal"]).holds.mean().groupby(level=0).mean()
)
pd.set_option("display.width", 200)
print((table * 100).round(1).to_string())
print("\nfork-track by rat:")
fork = info[info.environment == "fork-track"]
per = {}
for name in ("best score", "score x moved^1, floor 5", "most moved"):
    held = (
        b.loc[rules[name].values]
        .set_index("image_id")
        .holds.reindex(fork.index, fill_value=False)
    )
    per[name] = held.groupby(fork.animal).mean()
per["any of the five"] = (
    g.holds.any().reindex(fork.index, fill_value=False).groupby(fork.animal).mean()
)
print((pd.DataFrame(per) * 100).round(1).to_string())
print(
    "\nimages without a known scene:",
    int((~b.groupby("image_id").scene_known.first()).sum()),
    "of",
    b.image_id.nunique(),
)
