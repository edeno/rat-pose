"""Our label tables as a SLEAP label file."""

import numpy as np
import pandas as pd
import sleap_io as sio

from rat_pose.keypoints import LEDS


def fit_frames(
    images: pd.DataFrame, points: pd.DataFrame, names: list[str]
) -> pd.DataFrame:
    """Images in which every point of a skeleton is placed or known to be out of sight.

    SLEAP teaches a model that a point missing from a frame cannot be seen. That holds
    for a point marked hidden, and for an LED that no frame of the recording has, which
    the rat does not carry. Any other blank says nothing, so its frame is left out.
    """
    points = points[points.keypoint.isin(names)]
    state = points.set_index(["image_id", "keypoint"]).state.unstack()
    state = state.reindex(index=images.image_id, columns=names)
    placed = (state == "placed").to_numpy()
    never = ~pd.DataFrame(placed).groupby(images.video.to_numpy()).transform("any")
    not_carried = never.to_numpy() & np.isin(names, list(LEDS))
    explained = state.notna().to_numpy() | not_carried
    return images[explained.all(axis=1) & placed.any(axis=1)]


def to_labels(
    images: pd.DataFrame,
    points: pd.DataFrame,
    names: list[str],
    empty: list[str] | None = None,
    repeats: int = 1,
) -> sio.Labels:
    """One rat in each image, with the placed points of a skeleton.

    Every other point is given as not visible, so pass only ``fit_frames``. Each
    recording becomes one SLEAP video made of its image files. ``empty`` are pictures
    with no rat, each added ``repeats`` times as a frame marked so, which teaches a
    model to find nothing there.
    """
    skeleton = sio.Skeleton(list(names))  # it turns the list it is given into nodes
    placed = points[(points.state == "placed") & points.keypoint.isin(names)]
    placed = placed.set_index(["image_id", "keypoint"])
    xy = np.stack(
        [
            placed[axis].unstack().reindex(index=images.image_id, columns=names)
            for axis in ("x", "y")
        ],
        axis=-1,
    )  # (n_images, n_names, 2)
    where = dict(zip(images.image_id, xy, strict=True))
    frames, videos = [], []
    for _, recording in images.groupby(["video", "width", "height"], sort=True):
        video = sio.Video.from_filename(recording.path.tolist())
        videos.append(video)
        for number, image_id in enumerate(recording.image_id):
            rat = sio.Instance.from_numpy(where[image_id], skeleton=skeleton)
            frames.append(sio.LabeledFrame(video, number, [rat]))
    for path in empty or []:
        video = sio.Video.from_filename([path] * repeats)
        videos.append(video)
        frames += [
            sio.LabeledFrame(video, number, [], is_negative=True)
            for number in range(repeats)
        ]
    return sio.Labels(frames, videos=videos, skeletons=[skeleton])
