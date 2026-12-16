"""Export splits as COCO files that DeepLabCut's ``COCOLoader`` can read."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rat_pose.keypoints import HEAD, KEYPOINTS, LEDS

BOX_MARGIN = 0.35  # body lengths added on each side of the labelled points
TAIL_ROOM = 0.9  # the same around the body alone; holds 99% of labelled tail tips
BEYOND_BODY = frozenset({"tailMid", "tailTip"})
HEAD_ONLY_SIDE = 2.2  # box side in body lengths when only the head is labelled
TYPICAL_LENGTH = 0.13  # body length over image long side, for unmeasured rigs
MEASURED_BY_EYE = {("toby", "hexmaze"): 135.0}  # 20 frames; no tail base labels

# (animal, environment, image width, image height) -> pixels
BodyLengths = dict[tuple[str, str | None, int, int], float]


def body_lengths(images: pd.DataFrame, points: pd.DataFrame) -> BodyLengths:
    """Stretched-out distance in pixels from LED midpoint to tail base.

    This is the 90th percentile over frames, so that a rat curled up in a sleep box
    is not measured as a smaller rat. Image size is part of the key because some rats
    were filmed at several zooms in one environment.

    Returns
    -------
    dict
        Groups without both points in any frame are absent.
    """
    placed = points[points.state == "placed"]
    leds = placed[placed.keypoint.isin(LEDS)].groupby("image_id")[["x", "y"]].mean()
    tail = placed[placed.keypoint == "tailBase"].set_index("image_id")[["x", "y"]]
    offset = (leds - tail).dropna()
    length = np.hypot(offset.x, offset.y).rename("length")
    table = images.join(length, on="image_id").dropna(subset="length")
    keys = ["animal", "environment", "width", "height"]
    stretched = table.groupby(keys, dropna=False).length.quantile(0.9)
    return {
        (animal, None if pd.isna(env) else env, int(w), int(h)): float(v)
        for (animal, env, w, h), v in stretched.items()
    }


def estimate_body_length(
    lengths: BodyLengths, animal: str, environment: str | None, size: tuple[int, int]
) -> float:
    """Best available length: this rat, then this camera, this rig, then typical."""
    environment = None if pd.isna(environment) else environment
    if (animal, environment, *size) in lengths:
        return lengths[animal, environment, *size]
    if (animal, environment) in MEASURED_BY_EYE:
        return MEASURED_BY_EYE[animal, environment]
    if environment is not None:
        same_rig = {key: v for key, v in lengths.items() if key[1] == environment}
        same_camera = [v for key, v in same_rig.items() if key[2:] == tuple(size)]
        if same_rig:
            return float(np.median(same_camera or list(same_rig.values())))
    return TYPICAL_LENGTH * max(size)


def make_box(
    xy: np.ndarray,
    size: tuple[int, int],
    body_length: float,
    *,
    head_only: bool,
    margin: float = BOX_MARGIN,
) -> list[float]:
    """Box the rat from its labelled points.

    Parameters
    ----------
    xy : np.ndarray, shape (n_points, 2)
    size : tuple of int
        Image width and height, used to clip the box.
    body_length : float
        In pixels.
    head_only : bool
        Use a square around the head, since the body could point any way.
    margin : float
        Body lengths added on each side of the points.

    Returns
    -------
    list of float
        x, y, width, height.
    """
    if head_only:
        center = xy.mean(axis=0)
        half = (HEAD_ONLY_SIDE / 2 + margin - BOX_MARGIN) * body_length
        low, high = center - half, center + half
    else:
        low = xy.min(axis=0) - margin * body_length
        high = xy.max(axis=0) + margin * body_length
    low, high = np.clip(low, 0, size), np.clip(high, 0, size)
    return np.round([*low, *(high - low)], 2).tolist()


def to_coco(
    images: pd.DataFrame,
    points: pd.DataFrame,
    lengths: BodyLengths,
    *,
    tail_room: bool = False,
) -> dict:
    """Build a COCO dictionary for images that have at least one placed point.

    Visibility is 2 for placed points and 0 for hidden ones, which teaches the model
    the point is not there. It is -1 for points nobody labelled, which DeepLabCut
    ignores.

    Boxes are drawn around all placed points, so they hold the tail only where somebody
    labelled it. With ``tail_room`` they are drawn around the body alone, with enough
    room on every side for the tail, so that they do not depend on tail labels.
    """
    margin = TAIL_ROOM if tail_room else BOX_MARGIN
    column = points.keypoint.map({k: i for i, k in enumerate(KEYPOINTS)}).to_numpy()
    xy = points[["x", "y"]].to_numpy()
    placed, hidden = ((points.state == s).to_numpy() for s in ("placed", "hidden"))
    rows_of = points.groupby("image_id").indices
    coco_images, annotations = [], []
    for number, image in enumerate(images.itertuples(), start=1):
        rows = rows_of.get(image.image_id)
        if rows is None or not placed[rows].any():
            continue
        flat = np.full((len(KEYPOINTS), 3), -1.0)
        flat[column[rows[hidden[rows]]]] = 0
        rows = rows[placed[rows]]
        flat[column[rows], :2], flat[column[rows], 2] = xy[rows], 2
        size = (image.width, image.height)
        length = estimate_body_length(lengths, image.animal, image.environment, size)
        boxed = rows
        if tail_room:
            body = [r for r in rows if KEYPOINTS[column[r]] not in BEYOND_BODY]
            boxed = body or rows
        head_only = {KEYPOINTS[c] for c in column[boxed]} <= HEAD
        box = make_box(xy[boxed], size, length, head_only=head_only, margin=margin)
        coco_images.append(
            {
                "id": number,
                "file_name": str(image.path),
                "width": int(image.width),
                "height": int(image.height),
            }
        )
        annotations.append(
            {
                "id": number,
                "image_id": number,
                "category_id": 1,
                "keypoints": flat.ravel().tolist(),
                "num_keypoints": len(rows),
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
                "box_source": "head_only" if head_only else "points",
            }
        )
    category = {"id": 1, "name": "rat", "keypoints": list(KEYPOINTS)}
    return {
        "images": coco_images,
        "annotations": annotations,
        "categories": [category],
    }


def export_coco(
    out: Path, images: pd.DataFrame, points: pd.DataFrame, splits: list[str]
) -> None:
    """Write ``annotations/<split>.json`` for each split."""
    lengths = body_lengths(images, points)
    folder = Path(out) / "annotations"
    folder.mkdir(parents=True, exist_ok=True)
    for split in splits:
        coco = to_coco(images[images.split == split], points, lengths)
        (folder / f"{split}.json").write_text(json.dumps(coco))
