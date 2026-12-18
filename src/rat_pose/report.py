"""Score model runs on the held-out frames. All reported numbers come through here."""

from importlib.resources import files
from pathlib import Path

import pandas as pd

from rat_pose.adaptation import load_adaptation_videos
from rat_pose.build import load_corrections, read_dataset
from rat_pose.coco import body_lengths
from rat_pose.keypoints import LEDS, canonical_name, name_points
from rat_pose.metrics import bootstrap, match_rate_at_wrong, rates, score
from rat_pose.splits import TEST
from rat_pose.train import hide_lab_blanks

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
    table = name_points(raw.assign(source_project=project))
    table = table.drop(columns=["source_keypoint", "source_project"])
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


def load_hard_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The checked LED labels of the hard frames, and what makes each frame hard."""
    folder = files(__package__)
    leds = pd.read_csv(folder.joinpath("hard_leds.csv"))
    return leds, pd.read_csv(folder.joinpath("hard_tags.csv"))


def with_checked_leds(points: pd.DataFrame, checked: pd.DataFrame) -> pd.DataFrame:
    """Replace the LED labels of the hard frames with the checked ones.

    An LED that stayed unclear is left out, so it is not judged. Frames that ``points``
    does not have are ignored.
    """
    checked = checked[checked.image_id.isin(points.image_id)]
    older = points.image_id.isin(checked.image_id) & points.keypoint.isin(
        checked.keypoint.unique()
    )
    clear = checked.loc[checked.state != "unclear", ["image_id", "keypoint", "x", "y"]]
    clear = clear.assign(state=checked.state)
    return pd.concat([points[~older], clear], ignore_index=True)


def score_run(
    run: Path,
    data: Path,
    images: pd.DataFrame | None = None,
    hide_blanks: bool = False,
    checked_leds: bool = False,
) -> pd.DataFrame:
    """Score one run folder, adding the split of each point.

    ``images`` limits the scoring to these rows, for a model that was only run on some
    images, and their ``split`` is used instead of the saved one. ``hide_blanks`` counts
    a confident answer for a blank LED as wrong, where the recording usually labels that
    LED. ``checked_leds`` judges the LEDs of the hard frames by their checked labels.
    """
    everything, points, disputed = read_dataset(data)
    trained_on: set[str] = set()
    if (run / "raw.csv").exists():
        project = (run / "source.txt").read_text().strip()
        raw = pd.read_csv(run / "raw.csv")
        predictions = from_tensorflow(raw, project)
        trained_on = training_animals(project, data)
    else:
        predictions = pd.read_parquet(run / "predictions.parquet")
        # saved by a version that used other names
        predictions["keypoint"] = predictions.keypoint.map(canonical_name)
    images = everything if images is None else images
    chosen = scoring_images(images, load_adaptation_videos(), trained_on)
    if hide_blanks:
        points = hide_lab_blanks(chosen, points, disputed, load_corrections())
    lengths = body_lengths(everything, points)
    if checked_leds:
        points = with_checked_leds(points, load_hard_frames()[0])
    scored = score(predictions, points, chosen, lengths)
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


def summarize_at(
    scored: pd.DataFrame, threshold: float, draws: int = 2000
) -> pd.DataFrame:
    """Usable and wrong rates at one confidence threshold, for each keypoint.

    Rates are means over animals, and the row ``all`` is their mean over keypoints. The
    95% range comes from drawing the animals again, and the videos of each.
    """
    parts = [*scored.groupby("keypoint"), ("all", scored)]
    rows = []
    for name, part in parts:
        mean = rates(part, threshold).groupby("keypoint")[["usable", "wrong"]].mean()
        ends = bootstrap(part, threshold, draws).quantile([0.025, 0.975])
        row = {"keypoint": name, "animals": part.animal.nunique(), "points": len(part)}
        for rate in ("usable", "wrong"):
            row[rate] = mean[rate].mean()
            row[f"{rate}_low"], row[f"{rate}_high"] = ends[rate]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_hard(
    scored: pd.DataFrame, tags: pd.DataFrame, threshold: float
) -> pd.DataFrame:
    """Count how the LEDs of the hard frames came out, for each kind of difficulty.

    ``usable`` is out of the placed LEDs. ``wrong`` is out of placed and hidden ones:
    confident and far off, or confident where the LED is hidden.
    """
    leds = scored[scored.keypoint.isin(LEDS)].merge(tags, on="image_id")
    confident = leds.confidence > threshold
    leds = leds.assign(
        usable=leds.usable & confident, wrong=leds.wrong & confident, points=1
    )
    table = leds.groupby("tag").agg(
        frames=("image_id", "nunique"),
        points=("points", "sum"),
        placed=("placed", "sum"),
        usable=("usable", "sum"),
        wrong=("wrong", "sum"),
    )
    table["usable_rate"] = table.usable / table.placed
    table["wrong_rate"] = table.wrong / table.points
    return table.reset_index()
