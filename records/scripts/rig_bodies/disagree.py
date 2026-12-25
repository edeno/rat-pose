"""Predict pictures with two trainings of one recipe, to see where they disagree.

usage: disagree.py clips            cuts moments out of the clips of runs/mining
       disagree.py dataset|clips RUN [FINDER]   predicts them with RUN behind FINDER
                                 (release_rear unless named)
       (from the repository, PYTHONPATH=src)

Two trainings that differ only in their seed put a point in two places where the labels
they learned from do not settle it, which needs no label to find out. Writes in
runs/disagree: clips/*.png, a frame every 1.5 seconds of each clip but its first
and last ten seconds, with its difference from the clip's empty scene; clips.parquet,
which says which clip and frame each is; and SET-RUN.parquet, the predictions.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

from rat_pose.predict import run_shared
from rat_pose.scene import (
    EmptyScene,
    save_with_scene,
    scene_images,
    spread_frames,
)
from rat_pose.train import saved_version

OUT, DATA, SHARED = Path("runs/disagree"), Path("data-final"), Path("runs/shared")
EVERY, EDGE = 1.5, 10  # seconds


def cut(clip: Path) -> pd.DataFrame:
    """Save the moments of one clip, one row each."""
    cv2.setNumThreads(1)
    film = cv2.VideoCapture(str(clip))
    fps, total = film.get(cv2.CAP_PROP_FPS), int(film.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = {
        round(second * fps)
        for second in pd.Series(range(int((total / fps - 2 * EDGE) / EVERY))) * EVERY
        + EDGE
    }
    scene, rows = EmptyScene(spread_frames(clip)), []
    for i in range(total):  # read in order: seeking can land on another frame
        if not film.grab():
            break
        if i in wanted:
            name = f"{clip.stem}-{i}"
            save_with_scene({name: film.retrieve()[1]}, OUT / "clips", scene)
            path = str(OUT.resolve() / f"clips/{name}.png")
            rows.append(
                {"image_id": name, "path": path, "video": clip.stem, "frame": i}
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        (OUT / "clips").mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(8) as pool:
            parts = list(pool.map(cut, sorted(Path("runs/mining").glob("*.mp4"))))
        table = pd.concat(parts, ignore_index=True)
        table.to_parquet(OUT / "clips.parquet")
        print(len(table), "moments of", table.video.nunique(), "clips")
        sys.exit()
    which, run, finder_run = [*sys.argv[1:], "release_rear"][:3]
    if which == "clips":
        images = pd.read_parquet(OUT / "clips.parquet")
    else:
        images = pd.read_parquet(DATA / "images.parquet")
        images = scene_images(images[images.split != "excluded"], DATA)
    config = SHARED / run / "pose/train/pytorch_config.yaml"
    pose = saved_version(SHARED / run / "pose", 30)
    finder = saved_version(SHARED / finder_run / "detector", 10)
    made = run_shared(images, config, pose, finder, "cuda:0")
    made.to_parquet(OUT / f"{which}-{run}.parquet")
    print(which, run, made.image_id.nunique(), "pictures")
