"""Choose the frames and labels that the models learn from."""

from collections.abc import Collection, Sequence

import numpy as np
import pandas as pd

from rat_pose.keypoints import (
    HEAD,
    KEYPOINTS,
    LEDS,
    OTHER_SPOT,
    REDEFINED,
    RETIRED,
)
from rat_pose.splits import TEST

MAX_REPEATS = 3
MAX_RIG_REPEATS = 4  # a rig of a few frames would otherwise be shown a hundred times
SEVERAL_RATS = {"20211128_ch65_1"}  # videos with rats that nobody labelled
REAR = frozenset(  # the back end of the body
    {
        "spine4",
        "spine5",
        "hindJointL",
        "hindJointR",
        "hindlimbL",
        "hindlimbR",
        "tailBase",
    }
)
USUALLY_LABELLED = 0.3  # share of a recording's frames in which an LED is labelled
REPLAY_SURE = 0.6  # confidence from which a model's own point is trained as a label
REPLAY_LABELS = (
    1000  # a point with fewer labels is not replayed: the model is not good at it
)


def _require_rigs(images: pd.DataFrame, rigs: Sequence[str]) -> None:
    absent = set(rigs) - set(images.environment)
    if absent:
        raise ValueError(f"no images of {sorted(absent)}")


def select_training(
    images: pd.DataFrame,
    *,
    every_split: bool = False,
    without_rigs: Sequence[str] = (),
    without_frames: Collection[str] = (),
) -> pd.DataFrame:
    """The images that models may learn from.

    ``every_split`` adds the validation and test images. That is for the model that is
    given out, after the same training without them was scored. ``without_rigs`` leaves
    out every image of these environments, to test them as rigs the model has not seen.
    Their rats stay in through videos from other rigs. ``without_frames`` leaves out
    the images with these ids, to score points that were labelled in them later.

    Raises
    ------
    ValueError
        If a rig to leave out has no images.
    """
    splits = ["train", "val", *TEST] if every_split else ["train"]
    chosen = images[images.split.isin(splits)]
    if without_rigs:
        _require_rigs(images, without_rigs)
        chosen = chosen[~chosen.environment.isin(without_rigs)]
    return chosen[~chosen.image_id.isin(without_frames)]


def finder_images(
    images: pd.DataFrame, points: pd.DataFrame, head_rigs: Sequence[str] = ()
) -> pd.DataFrame:
    """Images whose box is good enough to teach the rat finder.

    Leaves out images without a labelled point at the back end of the body: with the
    head alone the box is a large guess, and with labels down to the shoulders it cuts
    off the body and tail. Also leaves out videos that show rats without a box,
    because those would be taught as background. Both are still useful to the pose
    model, which sees one labelled rat at a time.

    In ``head_rigs``, environments too dark to see the body, an image whose labels are
    all on the head is taken as well: a large guess is then the best box there is.

    Raises
    ------
    ValueError
        If one of ``head_rigs`` has no images.
    """
    placed = points[points.state == "placed"]
    good = set(placed.image_id[placed.keypoint.isin(REAR)])
    if head_rigs:
        _require_rigs(images, head_rigs)
        only_head = placed.keypoint.isin(HEAD).groupby(placed.image_id).all()
        dark = set(images.image_id[images.environment.isin(head_rigs)])
        good |= dark & set(only_head.index[only_head])
    one_rat = ~images.video.isin(SEVERAL_RATS)
    return images[one_rat & images.image_id.isin(good)]


def hide_led_blanks(
    images: pd.DataFrame, points: pd.DataFrame, disputed: pd.DataFrame
) -> pd.DataFrame:
    """Mark an LED hidden where it is blank but its recording usually labels it.

    Labelling projects do not say why a point is blank. LEDs are the exception: when a
    recording normally has the label, a missing one mostly means the LED was covered or
    turned away. LEDs in ``disputed`` (image_id, keypoint) are left unlabelled: people
    placed them, but not in the same spot. So are red LEDs beside another labelled red
    LED, because people often label only one of a holder.
    """
    labelled = points.groupby(["image_id", "keypoint"]).size().unstack()
    labelled = labelled.reindex(index=images.image_id, columns=LEDS).notna()
    share = labelled.groupby(images.video.to_numpy()).transform("mean")
    red = [k for k in labelled if k.startswith("redLED")]
    teach = ~labelled & (share >= USUALLY_LABELLED)
    teach[red] = teach[red].mul(~labelled[red].any(axis=1), axis=0)
    blank = teach.stack()
    hidden = blank[blank].index.to_frame(index=False)
    hidden.columns = ["image_id", "keypoint"]
    pairs = pd.MultiIndex.from_frame(disputed[["image_id", "keypoint"]])
    hidden = hidden[~pd.MultiIndex.from_frame(hidden).isin(pairs)]
    hidden = hidden.assign(x=np.nan, y=np.nan, state="hidden")
    return pd.concat([points, hidden], ignore_index=True)


def hide_lab_blanks(
    images: pd.DataFrame,
    points: pd.DataFrame,
    disputed: pd.DataFrame,
    corrections: pd.DataFrame,
) -> pd.DataFrame:
    """``hide_led_blanks`` where a blank tells something.

    In the frames we labelled ourselves a hidden LED is marked, so a blank means not
    judged. A label that a correction removed was wrong, which says nothing either.
    """
    removed = corrections[corrections.x.isna()]
    lab = images[images.project_count > 0]
    return hide_led_blanks(lab, points, pd.concat([disputed, removed]))


def entries_of(coco: dict) -> list[tuple[dict, dict]]:
    """Each image of a COCO dictionary with its annotation, of which it has one."""
    by_image = {a["image_id"]: a for a in coco["annotations"]}
    return [(image, by_image[image["id"]]) for image in coco["images"]]


def with_entries(coco: dict, entries: list[tuple[dict, dict]]) -> dict:
    """The COCO dictionary with these entries, which may repeat, numbered anew."""
    images = [{**image, "id": n} for n, (image, _) in enumerate(entries, 1)]
    annotations = [
        {**annotation, "id": n, "image_id": n}
        for n, (_, annotation) in enumerate(entries, 1)
    ]
    return {**coco, "images": images, "annotations": annotations}


def balance(
    coco: dict, animals: dict[str, str], more: dict[str, int] | None = None
) -> dict:
    """Repeat the images of rats that have few.

    Each rat is brought towards the median number of images, at most ``MAX_REPEATS``
    times each. No image is dropped.

    Parameters
    ----------
    coco : dict
        With exactly one annotation per image.
    animals : dict
        The rat in each image, by file name.
    more : dict, optional
        How many times as often to show an image, by file name, on top of that.
    """
    more = more or {}
    count = pd.Series([animals[i["file_name"]] for i in coco["images"]]).value_counts()
    repeats = (count.median() / count).round().clip(1, MAX_REPEATS).astype(int)
    shown = []
    for entry in entries_of(coco):
        name = entry[0]["file_name"]
        shown += [entry] * (repeats[animals[name]] * more.get(name, 1))
    return with_entries(coco, shown)


def balance_rigs(coco: dict, rigs: dict[str, str | None]) -> dict:
    """Repeat the images of rigs that have a small share of the entries.

    Each rig is brought towards an equal share, at most ``MAX_RIG_REPEATS`` times. No
    image is dropped, so a large rig keeps more than its share. Images whose rig is not
    known, None in ``rigs`` (by file name), stay as they are.
    """
    entries = entries_of(coco)
    of_entry = pd.Series([rigs[image["file_name"]] for image, _ in entries])
    count = of_entry.value_counts()  # without the unknown ones
    repeats = (count.mean() / count).round().clip(1, MAX_RIG_REPEATS).astype(int)
    times = of_entry.map(repeats).fillna(1).astype(int)
    shown = [entry for entry, n in zip(entries, times, strict=True) for _ in range(n)]
    return with_entries(coco, shown)


def add_labels(
    images: pd.DataFrame, points: pd.DataFrame, extra: pd.DataFrame
) -> tuple[pd.DataFrame, set[str]]:
    """Join points labelled later to the labels of frames already in the dataset.

    Only the placed ones of ``images`` are joined. A point such a labeller called
    hidden stays unlabelled: it says the labeller would have been guessing, not that
    the point is out of sight.

    Parameters
    ----------
    images : pd.DataFrame
        The frames in use, with image_id.
    points : pd.DataFrame
        The dataset's labels.
    extra : pd.DataFrame
        image_id, keypoint, state, x and y of the later labels, in image pixels.

    Returns
    -------
    The labels with the later ones after them, marked as labelled by "claude", and the
    frames that gained a label.

    Raises
    ------
    ValueError
        If a later label is of a point that the frame already has a label for.
    """
    extra = extra[(extra.state == "placed") & extra.image_id.isin(images.image_id)]
    both = extra.merge(points, on=["image_id", "keypoint"])
    if len(both):
        raise ValueError(f"{len(both)} points are already labelled")
    extra = extra.assign(labeler="claude", labeler_kind="claude")
    extra = extra.reindex(columns=points.columns)
    return pd.concat([points, extra], ignore_index=True), set(extra.image_id)


def until_redefined(points: pd.DataFrame) -> pd.DataFrame:
    """The labels without those of names that were defined anew since they were made.

    The dataset's labels under such a name mark the old spot (``keypoints.yaml``,
    ``redefined``). Without them a frame is unlabelled for the name, and labels made by
    the new definition can be added in their place (``add_labels``).
    """
    return points[~points.keypoint.isin(REDEFINED)]


def standard_points(images: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """The labels that follow the standard set of points.

    Leaves out the names retired from the set and, in a rig whose labels under a name
    mark another spot, that name's labels (``keypoints.yaml``). Training then ignores
    those points in those frames.

    Parameters
    ----------
    images : pd.DataFrame
        image_id and environment of each frame.
    points : pd.DataFrame
        The labels, with image_id and keypoint.
    """
    rig = points.image_id.map(images.set_index("image_id").environment)
    other = pd.Series(data=False, index=points.index)
    for name, names in OTHER_SPOT.items():
        other |= (rig == name) & points.keypoint.isin(names)
    return points[~points.keypoint.isin(RETIRED) & ~other]


def replay_points(
    points: pd.DataFrame,
    made: pd.DataFrame,
    sure: float = REPLAY_SURE,
    enough: int = REPLAY_LABELS,
) -> pd.DataFrame:
    """Body points a model is sure of, where nobody labelled or hid the point.

    Training ignores a point that a frame's labels lack, and a model loses such a point
    in the frames of a project that never labels it. Training on an earlier model's
    own answer there holds the point in place (DeepLabCut calls this memory replay).
    LEDs are left out: a missing LED label has rules of its own, see
    ``hide_led_blanks``. So are points that people placed fewer than ``enough`` times
    in the model's frames, where its answers would outnumber the labels it learned from.

    Parameters
    ----------
    points : pd.DataFrame
        The labels, with image_id and keypoint; hidden points count as labelled.
    made : pd.DataFrame
        A model's image_id, keypoint, x, y and confidence.

    Returns
    -------
    pd.DataFrame
        image_id, keypoint, x, y of the points to fill in.
    """
    known = pd.MultiIndex.from_frame(points[["image_id", "keypoint"]])
    placed = points[(points.state == "placed") & points.image_id.isin(made.image_id)]
    labels = placed.keypoint.value_counts().reindex(KEYPOINTS, fill_value=0)
    learned = set(labels.index[labels >= enough]) - LEDS
    keep = (made.confidence >= sure) & made.keypoint.isin(learned)
    keep &= ~pd.MultiIndex.from_frame(made[["image_id", "keypoint"]]).isin(known)
    return made.loc[keep, ["image_id", "keypoint", "x", "y"]].reset_index(drop=True)
