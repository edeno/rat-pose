"""Combine every project's labels into one row per image and keypoint."""

import pandas as pd

from rat_pose.keypoints import canonical_name
from rat_pose.metadata import parse_video

MAX_DISAGREEMENT_PX = 10.0


def video_name(folder: str) -> str:
    """Date, animal and epoch of a recording, such as 20250129_rs25_4."""
    key = parse_video(folder)
    return "_".join(map(str, key)) if key else folder


def merge_labels(
    sources: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Merge labels of identical images.

    Labels of one point are averaged when they all lie within ``MAX_DISAGREEMENT_PX`` of
    each other. Exact copies count once, since projects are often started from a copy of
    another. Otherwise the point is left out and listed as a conflict.

    Returns
    -------
    images : pd.DataFrame
        One row per image. ``all_videos`` lists every video name the image was filed
        under, ``video`` the first of them.
    points : pd.DataFrame
        One row per placed point.
    conflicts : pd.DataFrame
        The source rows of every point left out.
    """
    sources = sources.assign(video=sources.folder.map(video_name))
    images = sources.groupby("image_id", as_index=False).agg(
        path=("path", "first"),
        width=("width", "first"),
        height=("height", "first"),
        video=("video", "min"),
        all_videos=("video", lambda v: sorted(set(v))),
        project_count=("source_project", "nunique"),
        source_projects=("source_project", lambda p: sorted(set(p))),
    )

    named = ["source_keypoint", "source_project"]
    names = sources[named].drop_duplicates()
    names = names.assign(
        keypoint=[canonical_name(*row) for row in names.itertuples(index=False)]
    )
    labels = sources.merge(names, on=named, how="left", validate="many_to_one")
    labels = labels.dropna(subset="keypoint")
    key = ["image_id", "keypoint"]
    distinct = labels.drop_duplicates([*key, "x", "y"])

    pairs = distinct.merge(distinct, on=key, suffixes=("", "_other"))
    apart = (pairs.x - pairs.x_other) ** 2 + (pairs.y - pairs.y_other) ** 2
    conflicting = pd.MultiIndex.from_frame(
        pairs.loc[apart > MAX_DISAGREEMENT_PX**2, key]
    )
    conflicts = labels[pd.MultiIndex.from_frame(labels[key]).isin(conflicting)]
    conflicts = conflicts.sort_values(key)

    kept = distinct[~pd.MultiIndex.from_frame(distinct[key]).isin(conflicting)]
    points = kept.groupby(key, as_index=False).agg(
        x=("x", "mean"),
        y=("y", "mean"),
        labeler=("labeler", lambda v: ";".join(sorted(set(v)))),
        source_project=("source_project", "first"),
    )
    points = points.assign(state="placed", labeler_kind="human", checked_by=None)
    return images, points, conflicts
