"""Score model runs on the held-out frames. All reported numbers come through here."""

from pathlib import Path

import pandas as pd

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.coco import body_lengths
from rat_pose.keypoints import canonical_name
from rat_pose.metrics import match_rate_at_wrong, rates, score
from rat_pose.splits import TEST
from rat_pose.train import hide_led_blanks

HELD_OUT = ("val", *TEST)
MIN_POINTS = 20  # fewer say little about a keypoint


def scoring_images(
    images: pd.DataFrame, adaptation: dict[str, list[str]], trained_on: set[str]
) -> pd.DataFrame:
    """Held-out images that no model may have trained on.

    Leaves out every video that supplies adaptation frames, so that models scored with
    and without adaptation use the same images, and the model's own training animals.
    """
    used = {video for videos in adaptation.values() for video in videos}
    adapted = images.all_videos.map(lambda names: not used.isdisjoint(names))
    keep = images.split.isin(HELD_OUT) & ~adapted & ~images.animal.isin(trained_on)
    return images[keep]


def from_tensorflow(raw: pd.DataFrame, project: str) -> pd.DataFrame:
    """Turn the output of ``scripts/predict_tf.py`` into a predictions table."""
    names = {
        name: canonical_name(name, project) for name in raw.source_keypoint.unique()
    }
    table = raw.assign(keypoint=raw.source_keypoint.map(names))
    table = table.dropna(subset="keypoint").drop(columns="source_keypoint")
    if table.duplicated(["image_id", "keypoint"]).any():
        raise ValueError("a keypoint is predicted twice for one image")
    return table.reset_index(drop=True)


def training_animals(project: str, data: Path) -> set[str]:
    """Animals labelled in a lab DeepLabCut project."""
    sources = pd.read_parquet(data / "sources.parquet")
    images = pd.read_parquet(data / "images.parquet")
    mine = sources.image_id[sources.source_project == project]
    if mine.empty:
        raise ValueError(f"no labels from {project} in the dataset")
    return set(images.animal[images.image_id.isin(mine)])


def common_points(scored: pd.DataFrame) -> pd.DataFrame:
    """Keep keypoints placed at least ``MIN_POINTS`` times on an animal in a rig."""
    groups = scored.groupby(["animal", "environment", "keypoint"], dropna=False)
    return scored[groups.placed.transform("sum") >= MIN_POINTS]


def score_run(
    run: Path,
    data: Path,
    images: pd.DataFrame | None = None,
    hide_blanks: bool = False,
) -> pd.DataFrame:
    """Score one run folder, adding the split of each point.

    ``images`` limits the scoring to these rows, for a model that was only run on some
    images, and their ``split`` is used instead of the saved one. ``hide_blanks`` counts
    a confident answer for a blank LED as wrong, where the recording usually labels that
    LED.
    """
    everything = pd.read_parquet(data / "images.parquet")
    points = pd.read_parquet(data / "points.parquet")
    trained_on: set[str] = set()
    if (run / "raw.csv").exists():
        project = (run / "source.txt").read_text().strip()
        raw = pd.read_csv(run / "raw.csv")
        predictions = from_tensorflow(raw, project)
        trained_on = training_animals(project, data)
    else:
        predictions = pd.read_parquet(run / "predictions.parquet")
    images = everything if images is None else images
    chosen = scoring_images(images, load_adaptation_videos(), trained_on)
    if hide_blanks:
        disputed = pd.read_csv(data / "conflicts.csv")
        points = hide_led_blanks(chosen, points, disputed)
    scored = score(predictions, points, chosen, body_lengths(everything, points))
    return scored.merge(chosen[["image_id", "split"]], on="image_id")


def summarize_run(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per split, environment and keypoint.

    ``usable`` allows 1% of points to be badly wrong and ``usable_5`` 5%; with about 100
    points the first is decided by one or two mistakes.
    """
    rows = []
    for (split, environment, keypoint), part in scored.groupby(
        ["split", "environment", "keypoint"], dropna=False
    ):
        point = match_rate_at_wrong(part)
        fixed = rates(part, 0.95)
        rows.append(
            {
                "split": split,
                "environment": environment,
                "keypoint": keypoint,
                "animals": part.animal.nunique(),
                "points": len(part),
                "usable": point.usable,
                "usable_5": match_rate_at_wrong(part, 0.05).usable,
                "usable_95": fixed.usable.mean(),
                "wrong_95": fixed.wrong.mean(),
            }
        )
    return pd.DataFrame(rows)
