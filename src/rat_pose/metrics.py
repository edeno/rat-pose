"""Score predictions in body lengths, giving every animal equal weight.

A prediction is *usable* if it is confident and within 0.10 body length of the label,
and *wrong* if it is confident and over 0.25 body length away, or confident about a
point that is hidden. In between, it is neither. Points nobody labelled are not scored.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from rat_pose.coco import BodyLengths, estimate_body_length

USABLE = 0.10  # body lengths
WRONG = 0.25


class OperatingPoint(NamedTuple):
    """Rates at one confidence threshold."""

    threshold: float
    usable: float
    wrong: float


def score(
    predictions: pd.DataFrame,
    points: pd.DataFrame,
    images: pd.DataFrame,
    lengths: BodyLengths,
) -> pd.DataFrame:
    """Compare one model's predictions with the labels.

    Returns
    -------
    pd.DataFrame
        One row per labelled point the model could predict: image_id, animal,
        environment, video, keypoint, placed, confidence, error (body lengths), usable
        and wrong. The last two say what the point counts as if the model is confident.

    Raises
    ------
    ValueError
        If a labelled point in ``images`` has no prediction row, or is neither placed
        nor hidden. A model that finds nothing must say so with NaN and confidence 0,
        not by leaving the row out.
    """
    labels = points[
        points.image_id.isin(images.image_id)
        & points.keypoint.isin(predictions.keypoint.unique())
    ]
    other = set(labels.state) - {"placed", "hidden"}
    if other:
        raise ValueError(f"cannot score points that are {sorted(other)}")
    columns = ["image_id", "keypoint", "x", "y", "confidence"]
    table = labels.merge(
        predictions[columns],
        on=["image_id", "keypoint"],
        how="left",
        suffixes=("_true", ""),
        validate="one_to_one",
    )
    missing = int(table.confidence.isna().sum())
    if missing:
        raise ValueError(f"{missing} labelled point(s) have no prediction row")
    info = images[["image_id", "animal", "environment", "video"]].assign(
        length=[
            estimate_body_length(lengths, i.animal, i.environment, (i.width, i.height))
            for i in images.itertuples()
        ]
    )
    table = table.merge(info, on="image_id", validate="many_to_one")
    table["placed"] = table.state == "placed"
    distance = np.hypot(table.x - table.x_true, table.y - table.y_true)
    table["error"] = distance / table.length
    found = table.x.notna()
    table["usable"] = table.placed & (table.error <= USABLE)
    table["wrong"] = found & (~table.placed | (table.error > WRONG))
    keep = ["image_id", "animal", "environment", "video", "keypoint", "placed"]
    return table[[*keep, "confidence", "error", "usable", "wrong"]]


def at_threshold(scored: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """The scores of a model that keeps silent up to this confidence.

    ``usable`` and ``wrong`` then say what each point counts as, and ``points`` is 1.
    """
    confident = scored.confidence > threshold
    return scored.assign(
        usable=scored.usable & confident, wrong=scored.wrong & confident, points=1
    )


def rates(scored: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Usable and wrong rates for each animal and keypoint.

    Usable is out of placed points; wrong is out of placed and hidden points.
    """
    table = at_threshold(scored, threshold)
    counts = ["usable", "placed", "wrong", "points"]
    sums = table.groupby(["animal", "keypoint"])[counts].sum()
    sums["usable"] /= sums.placed.where(sums.placed > 0)
    sums["wrong"] /= sums.points
    return sums.reset_index()


def match_rate_at_wrong(
    scored: pd.DataFrame, max_wrong: float = 0.01
) -> OperatingPoint:
    """Usable rate at the lowest threshold where at most ``max_wrong`` is wrong.

    Models put confidence on different scales, so this compares them fairly. Rates
    are averaged over animals for each keypoint, then over keypoints.
    """
    by_row = scored.groupby(["animal", "keypoint"]).placed
    size, placed = by_row.transform("size"), by_row.transform("sum")
    has_placed = scored[scored.placed].groupby("keypoint").animal.nunique()
    n_animals = scored.groupby("keypoint").animal.nunique()
    usable_weight = 1 / (placed.where(placed > 0) * scored.keypoint.map(has_placed))
    wrong_weight = 1 / (size * scored.keypoint.map(n_animals))
    table = pd.DataFrame(
        {
            "confidence": scored.confidence,
            "usable": (scored.usable * usable_weight).fillna(0) / len(has_placed),
            "wrong": scored.wrong * wrong_weight / len(n_animals),
        }
    )
    # ties share a fate: a threshold cannot separate equal confidences
    curve = table.groupby("confidence").sum().sort_index(ascending=False).cumsum()
    allowed = curve[curve.wrong <= max_wrong + 1e-12]
    if allowed.empty:
        return OperatingPoint(float(curve.index[0]), 0.0, 0.0)
    last = allowed.iloc[-1]
    lower = curve.index[len(allowed) :]
    threshold = float(lower[0]) if len(lower) else -np.inf
    return OperatingPoint(threshold, float(last.usable), float(last.wrong))


def right_animal_rate(
    predictions: pd.DataFrame, points: pd.DataFrame, images: pd.DataFrame
) -> float:
    """How often the predicted box holds the middle of the placed points.

    The share of images is worked out for each animal, then averaged over animals.
    """
    placed = points[(points.state == "placed") & points.image_id.isin(images.image_id)]
    middle = placed.groupby("image_id")[["x", "y"]].mean()
    box = predictions.drop_duplicates("image_id").set_index("image_id")
    table = images.set_index("image_id")[["animal"]].join(middle, how="inner")
    table = table.join(box[["box_x", "box_y", "box_w", "box_h"]])
    inside = table.x.between(table.box_x, table.box_x + table.box_w) & table.y.between(
        table.box_y, table.box_y + table.box_h
    )
    return float(inside.groupby(table.animal).mean().mean())


def bootstrap(
    scored: pd.DataFrame, threshold: float, *, n: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Resample animals, then videos within each, at a fixed threshold.

    Two models scored on the same images get the same draws, so subtracting their
    results gives the paired difference.

    Returns
    -------
    pd.DataFrame
        ``n`` rows with the average usable and wrong rates of each draw.
    """
    table = at_threshold(scored, threshold)
    names = ["usable", "placed", "wrong", "points"]
    counts = table.pivot_table(
        index=["animal", "video"],
        columns="keypoint",
        values=names,
        aggfunc="sum",
        fill_value=0,
    )
    n_keypoints = scored.keypoint.nunique()
    per_animal = [
        np.stack([group[k].to_numpy(float) for k in names])
        for _, group in counts.groupby(level="animal")
    ]  # each (4, n_videos, n_keypoints)
    rng = np.random.default_rng(seed)
    draws = np.empty((n, 2))
    for i in range(n):
        totals = np.empty((len(per_animal), 4, n_keypoints))
        for row, animal in enumerate(rng.integers(len(per_animal), size=len(totals))):
            videos = per_animal[animal]
            pick = rng.integers(videos.shape[1], size=videos.shape[1])
            totals[row] = videos[:, pick].sum(axis=1)
        for column, (top, bottom) in enumerate(((0, 1), (2, 3))):
            size = np.where(totals[:, bottom] > 0, totals[:, bottom], np.nan)
            rate = pd.DataFrame(totals[:, top] / size)
            draws[i, column] = rate.mean().mean()  # skips keypoints an animal lacks
    return pd.DataFrame(draws, columns=["usable", "wrong"])


def paired_difference(
    first: pd.DataFrame,
    first_threshold: float,
    second: pd.DataFrame,
    second_threshold: float,
    *,
    n: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap draws of the first model's rates minus the second's.

    Raises
    ------
    ValueError
        If the two tables do not cover the same points. Models that predict different
        keypoints must be cut to the shared ones first.
    """
    keys = ["image_id", "keypoint"]
    one, two = (pd.MultiIndex.from_frame(t[keys]) for t in (first, second))
    if len(one) != len(two) or len(one.symmetric_difference(two)):
        raise ValueError("both models must be scored on the same points")
    draws = bootstrap(first, first_threshold, n=n, seed=seed)
    return draws - bootstrap(second, second_threshold, n=n, seed=seed)
