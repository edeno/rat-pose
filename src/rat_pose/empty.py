"""Which videos give a picture of the scene without the rat."""

import numpy as np
import pandas as pd

STAYS = 0.35  # share of a video's labelled frames with the rat in one place


def staying(centres: pd.DataFrame, videos: pd.Series, reach: pd.Series) -> pd.Series:
    """How much of each video the rat spends in its most used place.

    The median of a video's labelled frames shows the scene without the rat only if the
    rat keeps moving: where it rests in half of them, it is in the median too. Seen in
    sleep boxes and home cages, and from about 0.37 as a faint shape.

    Parameters
    ----------
    centres : pd.DataFrame
        ``x`` and ``y`` of the rat in each labelled frame, indexed by image.
    videos, reach : pd.Series
        The video of each image, and the distance within which two frames count as
        the same place, by video.

    Returns
    -------
    pd.Series
        By video, the largest share of its frames within reach of one frame.
    """
    share = {}
    for video, group in centres.groupby(videos.reindex(centres.index)):
        xy = group[["x", "y"]].to_numpy()
        apart = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        share[video] = (apart < reach[video]).mean(axis=1).max()
    return pd.Series(share, dtype=float)
