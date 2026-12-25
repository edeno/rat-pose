"""Turn raw points of a whole video into tracks, and list the stretches to doubt.

Nothing is smoothed. Points are only left out or, for short gaps, filled in. The middle
of the tail is the exception: it is worked out from the whole tail.
"""

import numpy as np
import pandas as pd

from rat_pose.coco import TYPICAL_LENGTH
from rat_pose.keypoints import KEYPOINTS, LEDS, STANDARD

SURE = 0.5  # confidence below this counts as not found
JUMP = 0.5  # body lengths in one frame; about 2 m/s at 30 frames a second
FILL_SECONDS = 0.5  # a straight line over 0.5 s stays within 0.1 length 95% of the time
LEDS_APART = 1.5  # times their usual largest distance; they sit on a rigid holder
TAIL_POINT_SURE = 0.3  # enough for a point that only tells how the tail bends
MAIN_LEDS = ["greenLED", "redLED_C"]
LED_SURE = 0.9  # an LED this sure, with a tail base, was the rat in the rigs tried
DOUBT_COLUMNS = ["keypoint", "first_frame", "last_frame", "what"]


def to_dlc(table: pd.DataFrame, scorer: str) -> pd.DataFrame:
    """Arrange tracks as DeepLabCut does: one row per frame, scorer/bodyparts/coords.

    Points retired from the standard set are left out.
    """
    wide = table.pivot(
        index="image_id", columns="keypoint", values=["x", "y", "confidence"]
    )
    columns = [(value, k) for k in STANDARD for value in ("x", "y", "confidence")]
    wide = wide.reindex(columns=columns).astype(float)
    wide.columns = pd.MultiIndex.from_product(
        [[scorer], STANDARD, ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    return wide.rename_axis(index=None)


def body_length(x: pd.DataFrame, y: pd.DataFrame, size: tuple[int, int]) -> float:
    """Stretched-out distance in pixels from LED midpoint to tail base in one video.

    The same measure as ``rat_pose.coco.body_lengths``, from sure points. Falls back to
    a typical length for the image ``size`` if they are seldom found.
    """
    leds = [k for k in x if k in LEDS]
    reach = np.hypot(
        x[leds].mean(axis=1) - x["tailBase"], y[leds].mean(axis=1) - y["tailBase"]
    ).dropna()
    if len(reach) < 100:
        return TYPICAL_LENGTH * max(size)
    return float(reach.quantile(0.9))


def confirmed(x: pd.DataFrame, y: pd.DataFrame, confidence: pd.DataFrame) -> pd.Series:
    """Frames in which the points themselves say that the rat was found.

    The surer of the two main LEDs is very sure, the tail base is found, and the two
    are about as far apart as in the video's other such frames. Where the rat finder
    settles on a pump or a cable, the pose model is seldom sure of both.

    Parameters
    ----------
    x, y, confidence : pd.DataFrame
        One row per frame and one column per keypoint, as the model placed them.
    """
    leds = [k for k in MAIN_LEDS if k in confidence]
    rows = np.arange(len(confidence))
    surer = confidence[leds].fillna(0).to_numpy().argmax(axis=1)
    led = [table[leds].to_numpy()[rows, surer] for table in (x, y, confidence)]
    apart = np.hypot(led[0] - x["tailBase"], led[1] - y["tailBase"])
    found = (led[2] >= LED_SURE) & (confidence["tailBase"] >= SURE)
    usual = apart[found].median()
    return found & apart.between(usual / 2, usual * 1.5)


def stretches(flags: np.ndarray) -> np.ndarray:
    """First and last index of each run of True, shape (n_runs, 2)."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(flags, int), 0]))
    return np.c_[edges[::2], edges[1::2] - 1]


def drop_short_excursions(xy: np.ndarray, jump: float, longest: int) -> np.ndarray:
    """Remove a point where it briefly goes somewhere else.

    The track is cut at every gap and at every move of over ``jump`` pixels a frame,
    also across a gap. A piece of at most ``longest`` frames that starts or ends in such
    a move is left out.

    Parameters
    ----------
    xy : np.ndarray, shape (n_frames, 2)
        NaN where the point was not found.

    Returns
    -------
    np.ndarray, shape (n_frames, 2)
    """
    xy = xy.copy()
    found = np.flatnonzero(np.isfinite(xy[:, 0]))
    apart = np.diff(found)
    far = np.hypot(*np.diff(xy[found], axis=0).T) > jump * apart
    cuts = np.flatnonzero(far | (apart > 1)) + 1
    moved = np.r_[False, far[cuts - 1], False]  # whether a move cuts there, not a gap
    pieces = zip(np.split(found, cuts), moved[:-1], moved[1:], strict=True)
    for piece, before, after in pieces:
        if (before or after) and len(piece) <= longest:
            xy[piece] = np.nan
    return xy


def fill_gaps(xy: np.ndarray, jump: float, longest: int) -> np.ndarray:
    """Draw a straight line over gaps of at most ``longest`` frames.

    A gap stays open at the ends of the video, and where the line would move faster
    than ``jump`` pixels a frame.
    """
    xy = xy.copy()
    for first, last in stretches(~np.isfinite(xy[:, 0])):
        n = last - first + 1
        if n > longest or first == 0 or last == len(xy) - 1:
            continue
        a, b = xy[first - 1], xy[last + 1]
        if np.hypot(*(b - a)) / (n + 1) <= jump:
            xy[first : last + 1] = (
                a + (b - a) * (np.arange(1, n + 1) / (n + 1))[:, None]
            )
    return xy


def tail_middle(base: np.ndarray, on_tail: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Halfway along the tail, taken as a circular arc through three points.

    The model finds the tail well, but its middle point slides along it, because
    nothing marks the middle. So that point only tells how far the tail bends.

    Parameters
    ----------
    base, on_tail, tip : np.ndarray, shape (n_frames, 2)
        Where ``on_tail`` is NaN, or level with an end and close to the line between
        them, the tail is taken as straight. Where the arc is more than a half circle, a
        small error in ``on_tail`` moves the middle far, so ``on_tail`` itself is
        returned.

    Returns
    -------
    np.ndarray, shape (n_frames, 2)
        NaN where ``on_tail`` lies beside or beyond an end. In pictures of such frames
        one of the three points was wrong, and nothing tells which.
    """
    chord = tip - base
    length = np.hypot(*chord.T)
    with np.errstate(divide="ignore", invalid="ignore"):
        along_axis = chord / length[:, None]
        side_axis = np.c_[-along_axis[:, 1], along_axis[:, 0]]
        along = ((on_tail - base) * along_axis).sum(axis=1)
        side = ((on_tail - base) * side_axis).sum(axis=1)
        # the circle's centre lies beside the middle of the chord
        centre = (along**2 + side**2 - along * length) / (2 * side)
        radius = np.hypot(length / 2, centre)
        # the smaller height of the arc, written to stay exact for nearly straight tails
        height = np.sign(side) * (length / 2) ** 2 / (radius + np.abs(centre))
        between = (along > 0.05 * length) & (along < 0.95 * length)
        bent = between & (np.abs(side) > 1e-6 * length)
        curled = bent & (side * centre > 0)
        contradicted = ~between & (np.abs(side) > 0.05 * length)
    middle = (base + tip) / 2 + np.where(bent, height, 0)[:, None] * np.nan_to_num(
        side_axis
    )
    middle = np.where(curled[:, None], on_tail, middle)
    return np.where(contradicted[:, None], np.nan, middle)


def place_tail_middle(x: pd.DataFrame, y: pd.DataFrame, c: pd.DataFrame) -> None:
    """Replace tailMid, in place, in the frames where both ends of the tail are sure."""
    ends = c[["tailBase", "tailTip"]].min(axis=1)
    rows = ends.index[ends >= SURE]
    base, on_tail, tip = (
        np.c_[x.loc[rows, k], y.loc[rows, k]]
        for k in ("tailBase", "tailMid", "tailTip")
    )
    on_tail[(c.loc[rows, "tailMid"] < TAIL_POINT_SURE).to_numpy()] = np.nan
    middle = tail_middle(base, on_tail, tip)
    x.loc[rows, "tailMid"], y.loc[rows, "tailMid"] = middle.T
    c.loc[rows, "tailMid"] = ends[rows].where(np.isfinite(middle[:, 0]), 0.0)


def clean(
    table: pd.DataFrame, size: tuple[int, int], fps: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leave out unsure points and brief jumps, then fill short gaps.

    Parameters
    ----------
    table : pd.DataFrame
        Output of ``rat_pose.predict.track_video``.
    size : tuple of int
        Image width and height.

    Returns
    -------
    tracks : pd.DataFrame
        Columns image_id, keypoint, x, y and confidence. x and y are NaN where the point
        is left out, and then confidence is 0. Filled points have the lower confidence
        of the two ends.
    doubts : pd.DataFrame
        Stretches of frames, columns ``DOUBT_COLUMNS``. ``what`` is "filled", "missing",
        "jump" (kept on both sides of it), or "LEDs apart".
    summary : pd.DataFrame
        Per keypoint, the share of frames found, filled and missing, and the jumps.
    """
    values = ["x", "y", "confidence"]
    wide = table.pivot(index="image_id", columns="keypoint", values=values)
    x, y, c = (wide[v].copy() for v in values)
    frames = x.index.to_numpy()
    if not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError("the tracks must have every frame, from 0")
    if {"tailBase", "tailMid", "tailTip"} <= set(x):
        place_tail_middle(x, y, c)
    ok = c >= SURE
    x, y = x.where(ok), y.where(ok)
    jump = JUMP * body_length(x, y, size)
    longest = round(FILL_SECONDS * fps)
    tracks, rows = {}, []
    doubts: list[tuple[str, int, int, str]] = []

    def doubt(keypoint: str, flags: np.ndarray, what: str) -> None:
        doubts.extend((keypoint, a, b, what) for a, b in stretches(flags))

    for keypoint in [k for k in KEYPOINTS if k in x]:
        raw = np.c_[x[keypoint], y[keypoint]]
        kept = drop_short_excursions(raw, jump, longest)
        full = fill_gaps(kept, jump, longest)
        found, there = np.isfinite(kept[:, 0]), np.isfinite(full[:, 0])
        filled = there & ~found
        known = c[keypoint].where(found)
        ends = np.fmin(known.ffill(), known.bfill())  # its own where it was found
        confidence = np.where(there, ends, 0.0)
        tracks[keypoint] = pd.DataFrame(
            {
                "image_id": frames,
                "keypoint": keypoint,
                "x": full[:, 0],
                "y": full[:, 1],
                "confidence": confidence,
            }
        )
        moved = np.r_[False, np.hypot(*np.diff(full, axis=0).T) > jump]
        doubt(keypoint, filled, "filled")
        doubt(keypoint, ~there, "missing")
        doubt(keypoint, moved, "jump")
        rows.append(
            (keypoint, found.mean(), filled.mean(), (~there).mean(), moved.sum())
        )

    if set(MAIN_LEDS) <= set(tracks):
        a, b = (tracks[k] for k in MAIN_LEDS)
        gap = np.hypot(a.x - b.x, a.y - b.y)
        if gap.notna().any():
            doubt("LEDs", gap > LEDS_APART * gap.quantile(0.95), "LEDs apart")
    columns = ["keypoint", "found", "filled", "missing", "jumps"]
    return (
        pd.concat(tracks.values(), ignore_index=True),
        pd.DataFrame(doubts, columns=DOUBT_COLUMNS),
        pd.DataFrame(rows, columns=columns),
    )
