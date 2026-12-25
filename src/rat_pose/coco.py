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
MEASURED_BY_EYE: dict[
    tuple[str, str | None], float
] = {  # rats without tail base labels
    ("toby", "hexmaze"): 135.0,  # 20 frames
    ("lewis", "spoke-maze"): 98.0,  # 90th percentile of a model's tracks
    ("chip", "fan-maze"): 88.0,  # lewis's, by the size of the same ring of lights
}

# (animal, environment, image width, image height) -> pixels
BodyLengths = dict[tuple[str, str | None, int, int], float]


def leds_to_tail(placed: pd.DataFrame) -> pd.Series:
    """Pixels from LED midpoint to tail base, by image id, where a frame has both."""
    leds = placed[placed.keypoint.isin(LEDS)].groupby("image_id")[["x", "y"]].mean()
    tail = placed[placed.keypoint == "tailBase"].set_index("image_id")[["x", "y"]]
    offset = (leds - tail).dropna()
    return np.hypot(offset.x, offset.y).rename("length")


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
    length = leds_to_tail(points[points.state == "placed"])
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


def _rat_box(
    xy: np.ndarray,
    names: list[str],
    size: tuple[int, int],
    length: float,
    *,
    tail_room: bool,
) -> tuple[list[float], bool]:
    """Box around the placed points of one frame, and whether they are all on the head.

    ``xy``, shape (n_points, 2), are the places of ``names``. For ``tail_room`` see
    ``to_coco``; tail points then count only where there are no others.
    """
    if tail_room:
        body = [i for i, name in enumerate(names) if name not in BEYOND_BODY]
        if body:
            xy, names = xy[body], [names[i] for i in body]
    head_only = set(names) <= HEAD
    margin = TAIL_ROOM if tail_room else BOX_MARGIN
    return make_box(xy, size, length, head_only=head_only, margin=margin), head_only


def _fill(flat: np.ndarray, extra: pd.DataFrame, box: list[float]) -> None:
    """Place the points of ``extra`` that lie in the box and that nobody labelled.

    ``flat``, shape (n_keypoints, 3), has x, y and visibility, and is changed in place.
    """
    spot = extra[["x", "y"]].to_numpy()
    inside = ((spot >= box[:2]) & (spot <= np.add(box[:2], box[2:]))).all(1)
    at = extra.keypoint.map(KEYPOINTS.index).to_numpy()
    free = inside & (flat[at, 2] == -1)
    flat[at[free], :2], flat[at[free], 2] = spot[free], 2


def to_coco(
    images: pd.DataFrame,
    points: pd.DataFrame,
    lengths: BodyLengths,
    *,
    tail_room: bool = False,
    filled: pd.DataFrame | None = None,
    untaught: pd.DataFrame | None = None,
) -> dict:
    """Build a COCO dictionary for images that have at least one placed point.

    Visibility is 2 for placed points and 0 for hidden ones, which teaches the model
    the point is not there. It is -1 for points nobody labelled, which DeepLabCut
    ignores. ``filled`` (image_id, keypoint, x, y) gives such points a place that a
    model found, see ``rat_pose.training_data.replay_points``: they are taught like
    placed ones where they lie inside the box, and never move the box.
    ``untaught`` (image_id, keypoint) names labels that are not to be trained, see
    ``rat_pose.training_data.standard_points``: they still place the box and keep the
    frame, and are then marked as unlabelled.

    Boxes are drawn around all placed points, so they hold the tail only where somebody
    labelled it. With ``tail_room`` they are drawn around the body alone, with enough
    room on every side for the tail, so that they do not depend on tail labels.
    """
    column = points.keypoint.map({k: i for i, k in enumerate(KEYPOINTS)}).to_numpy()
    xy = points[["x", "y"]].to_numpy()
    placed, hidden = ((points.state == s).to_numpy() for s in ("placed", "hidden"))
    rows_of = points.groupby("image_id").indices
    filled_of = {} if filled is None else dict(tuple(filled.groupby("image_id")))
    untaught_of = {} if untaught is None else untaught.groupby("image_id").keypoint
    untaught_of = {i: [KEYPOINTS.index(k) for k in names] for i, names in untaught_of}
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
        names = [KEYPOINTS[c] for c in column[rows]]
        box, head_only = _rat_box(xy[rows], names, size, length, tail_room=tail_room)
        if image.image_id in filled_of:
            _fill(flat, filled_of[image.image_id], box)
        flat[untaught_of.get(image.image_id, [])] = -1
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
