"""Save short bursts of consecutive frames from a spread of the listed videos.

Reads runs/candidates/videos.parquet; writes PNGs and frames.parquet beside it.
"""
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OUT = Path("runs/candidates")
VIDEOS_PER_GROUP, BURSTS, LENGTH = 4, 8, 5  # group = one rat in one environment


def grab(video):
    cv2.setNumThreads(1)
    seed = int(hashlib.md5(video["name"].encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    capture = cv2.VideoCapture(video["path"])
    n, rows = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), []
    if n < 2000:
        return rows
    edges = np.linspace(0.02 * n, 0.98 * n, BURSTS + 1)
    for burst, start in enumerate(rng.uniform(edges[:-1], edges[1:]).astype(int)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        for step in range(LENGTH):
            ok, image = capture.read()
            if not ok:
                break
            image_id = f"{Path(video['name']).stem}_{start + step:07}"
            path = (OUT / "images" / f"{image_id}.png").resolve()
            cv2.imwrite(str(path), image)
            rows.append(
                dict(image_id=image_id, path=str(path), burst=burst, frame=start + step,
                     fps=capture.get(cv2.CAP_PROP_FPS), height=image.shape[0],
                     width=image.shape[1], video=video["name"], animal=video["animal"],
                     environment=video["environment"], labelled=video["labelled"])
            )
    return rows


if __name__ == "__main__":
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    videos = pd.read_parquet(OUT / "videos.parquet").sample(frac=1, random_state=0)
    videos = videos.sort_values("labelled", kind="stable")  # new videos first
    groups = videos.groupby(["animal", "environment"], dropna=False, sort=False)
    chosen = videos[groups.cumcount() < VIDEOS_PER_GROUP]
    with ProcessPoolExecutor(12) as pool:
        rows = [r for part in pool.map(grab, chosen.to_dict("records")) for r in part]
    frames = pd.DataFrame(rows)
    frames.to_parquet(OUT / "frames.parquet")
    print(len(chosen), "videos chosen;", frames.video.nunique(), "read;", len(frames), "frames;",
          frames.animal.nunique(), "rats")
    print(frames.groupby(frames.environment.fillna("?")).video.nunique())
