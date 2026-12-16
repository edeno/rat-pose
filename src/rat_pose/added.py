"""Frames we took from recordings and labelled ourselves, beside the lab's projects."""

from importlib.resources import files
from pathlib import Path

import pandas as pd

from rat_pose.merge import video_name
from rat_pose.sources import read_image

COLUMNS = [
    *("image_id", "recording", "frame", "keypoint", "state", "x", "y"),
    *("labeler", "labeler_kind", "checked_by"),
]


def load_added() -> pd.DataFrame:
    """Read our own labels, one row per point, from ``added_labels.csv``.

    ``recording`` is the name of the video, such as 20250129_RS25_04_r2.
    ``labeler_kind`` says what drafted the point: human, claude, lab model or shared
    model, the last being an earlier version of this project's own model.
    """
    return pd.read_csv(files(__package__).joinpath("added_labels.csv"))


def add_labels(
    images: pd.DataFrame, points: pd.DataFrame, added: pd.DataFrame, folder: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add our own frames to the merged images and points.

    Parameters
    ----------
    added : pd.DataFrame
        Columns ``COLUMNS``. x and y are in image pixels, empty for hidden points.
    folder : Path
        Holds the frames as ``IMAGE_ID.png``, where the id is the MD5 of the file.

    Raises
    ------
    ValueError
        If a frame is already in the dataset or its file changed, or a point is
        listed twice, outside the image, or without a position.
    """
    if added.empty:
        return images, points
    if added.duplicated(["image_id", "keypoint"]).any():
        raise ValueError("an added point is listed twice")
    again = set(added.image_id) & set(images.image_id)
    if again:
        raise ValueError(f"added frames already in the dataset: {sorted(again)}")
    rows = []
    for (image_id, recording), _ in added.groupby(["image_id", "recording"]):
        image = read_image(folder / f"{image_id}.png")
        if image["image_id"] != image_id:
            raise ValueError(f"{image['path']} is not the frame that was labelled")
        video = video_name(recording)
        source = {"project_count": 0, "source_projects": []}
        rows.append({**image, "video": video, "all_videos": [video], **source})
    new = pd.DataFrame(rows)
    size = added[["image_id"]].merge(new, on="image_id", validate="many_to_one")
    placed = (added.state == "placed").to_numpy()
    inside = added.x.between(0, size.width.to_numpy()) & added.y.between(
        0, size.height.to_numpy()
    )
    if not (inside.to_numpy() | ~placed).all():
        raise ValueError("an added point is outside its image or has no position")
    own = added.drop(columns=["recording", "frame"]).assign(source_project="added")
    return (
        pd.concat([images, new], ignore_index=True),
        pd.concat([points, own], ignore_index=True),
    )
