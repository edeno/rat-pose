"""Save a picture of the scene without the rat for the training videos that allow it.

    uv run scripts/empty_scenes.py

The picture is the median of a video's labelled frames, one for each state of the light
(``rat_pose.scene.EmptyScene``). Videos in which the rat rests are left out
(``rat_pose.empty.staying``). Pictures go to DATA/empty with a list, DATA/empty.parquet.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.build import read_dataset
from rat_pose.coco import leds_to_tail
from rat_pose.empty import STAYS, staying
from rat_pose.keypoints import LEDS
from rat_pose.scene import EmptyScene

UNKNOWN_LENGTH = 100.0  # pixels from an LED to the tail base where no frame has both


def save_scenes(job: tuple[str, list[str], Path]) -> list[str]:
    """Write one video's empty scenes; return their paths."""
    video, paths, folder = job
    scene = EmptyScene(np.stack([cv2.imread(path)[..., ::-1] for path in paths]))
    out = []
    for number, (_, _, typical, _) in enumerate(scene.states):
        out.append(str(folder / f"{video}_{number}.png"))
        cv2.imwrite(out[-1], typical[..., ::-1])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data-final"))
    args = parser.parse_args()

    images, points, _ = read_dataset(args.data)
    images = images[images.split == "train"]
    placed = points[(points.state == "placed") & points.image_id.isin(images.image_id)]
    videos = images.set_index("image_id").video
    length = leds_to_tail(placed).groupby(videos).median()
    reach = length.reindex(videos.unique()).fillna(UNKNOWN_LENGTH) / 2
    body = placed[placed.keypoint.isin(LEDS | {"tailBase"})]
    share = staying(body.groupby("image_id")[["x", "y"]].mean(), videos, reach)
    moving = share[share < STAYS].index

    folder = (args.data / "empty").resolve()
    folder.mkdir(exist_ok=True)
    chosen = images[images.video.isin(moving)]
    sizes = chosen.groupby(["video", "width", "height"])
    jobs = [(video, group.path.tolist(), folder) for (video, _, _), group in sizes]
    with ProcessPoolExecutor(16) as pool:
        saved = list(pool.map(save_scenes, jobs, chunksize=4))
    rows = [
        {"video": video, "path": path, "staying": share[video]}
        for (video, _, _), paths in zip(jobs, saved, strict=True)
        for path in paths
    ]
    table = pd.DataFrame(rows).merge(
        chosen.drop_duplicates("video")[["video", "animal", "environment"]], on="video"
    )
    table.to_parquet(args.data / "empty.parquet")
    print(f"{len(share)} training videos, {len(moving)} in which the rat keeps moving")
    print(f"{len(table)} pictures of {table.video.nunique()} videos, by rig:")
    print(table.environment.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
