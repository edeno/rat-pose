"""Build the merged dataset from the lab's DeepLabCut projects."""

import shutil
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path

import pandas as pd
import yaml

from rat_pose.added import add_labels, load_added
from rat_pose.coco import export_coco
from rat_pose.keypoints import canonical_name
from rat_pose.lab import source_roots
from rat_pose.merge import merge_labels
from rat_pose.metadata import environment_lookup, parse_video
from rat_pose.sources import read_sources
from rat_pose.splits import (
    SplitError,
    assign_splits,
    load_split_config,
    validate_splits,
)


def load_views() -> dict[str, str]:
    """Read the camera view of each video, recorded by eye in ``views.yaml``."""
    views = yaml.safe_load(files(__package__).joinpath("views.yaml").read_text())
    return {video: view for view, videos in views.items() for video in videos}


def load_swapped() -> set[str]:
    """Read the images whose LED names are exchanged, from ``swapped_leds.yaml``."""
    path = files(__package__).joinpath("swapped_leds.yaml")
    return set(yaml.safe_load(path.read_text()))


def fix_swapped_leds(points: pd.DataFrame, swapped: set[str]) -> pd.DataFrame:
    """Exchange the names of the red and green LED in the ``swapped`` images."""
    other = {"greenLED": "redLED_C", "redLED_C": "greenLED"}
    corrected = points.keypoint.replace(other)
    return points.assign(
        keypoint=points.keypoint.mask(points.image_id.isin(swapped), corrected)
    )


def load_corrections() -> pd.DataFrame:
    """Read the labels that were wrong, from ``label_corrections.csv``."""
    return pd.read_csv(files(__package__).joinpath("label_corrections.csv"))


def correct_labels(points: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """Replace single labels that were found to be wrong.

    Parameters
    ----------
    corrections : pd.DataFrame
        image_id, keypoint, x and y in image pixels, and decided_by (human or claude).
        Without x and y the label is removed, so the point is neither taught nor scored.
    """
    keys = ["image_id", "keypoint"]
    if corrections.duplicated(keys).any():
        raise ValueError("a label is corrected twice")
    wrong = pd.MultiIndex.from_frame(corrections[keys])
    kept = points[~pd.MultiIndex.from_frame(points[keys]).isin(wrong)]
    new = corrections.dropna(subset="x")
    new = new[new.image_id.isin(points.image_id)]
    new = new.rename(columns={"decided_by": "labeler_kind"})
    new = new.assign(state="placed", checked_by="correction")
    return pd.concat([kept, new], ignore_index=True)


def require_training(images: pd.DataFrame, added: set[str]) -> None:
    """Raise SplitError unless every frame we added is in training."""
    used = images[images.image_id.isin(added) & (images.split == "train")]
    missing = added - set(used.image_id)
    if missing:
        raise SplitError(f"added frames that are not in training: {sorted(missing)}")


def describe_images(images: pd.DataFrame, epochs: pd.DataFrame) -> pd.DataFrame:
    """Add animal, environment and view to each image."""
    environments = environment_lookup(epochs)
    views = load_views()
    keys = images.all_videos.map(lambda names: [parse_video(n) for n in names])

    def the_one(values, otherwise=None):
        found = set(values)
        return found.pop() if len(found) == 1 else otherwise

    return images.assign(
        animal=keys.map(lambda videos: the_one(v[1] for v in videos if v)),
        environment=keys.map(lambda videos: the_one(map(environments.get, videos))),
        view=images.all_videos.map(
            lambda names: the_one((views.get(n, "unknown") for n in names), "unknown")
        ),
    )


def copy_images(images: pd.DataFrame, folder: Path) -> pd.DataFrame:
    """Copy each image to ``folder`` once and return the table with new paths."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in images.itertuples():
        target = folder / f"{row.image_id}.png"
        if not target.exists():
            partial = target.with_suffix(".partial")
            shutil.copyfile(row.path, partial)
            partial.rename(target)
        paths.append(str(target))
    return images.assign(path=paths)


def build_dataset(out: Path, roots: Iterable[Path] | None = None) -> pd.DataFrame:
    """Read, merge, split and export every label. Returns the image table.

    ``roots`` hold the DeepLabCut projects; by default those in ``lab.yaml``.
    """
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    epochs_file = out / "epochs.parquet"
    if not epochs_file.exists():
        raise FileNotFoundError(
            f"{epochs_file} is missing. Create it with: "
            'uv run --with "datajoint<0.15" scripts/fetch_epochs.py'
        )
    epochs = pd.read_parquet(epochs_file)

    sources, report = read_sources(source_roots() if roots is None else roots)
    images, points, conflicts = merge_labels(sources)
    points = fix_swapped_leds(points, load_swapped())
    points = correct_labels(points, load_corrections())
    added = load_added()
    images, points = add_labels(images, points, added, out / "added")
    images = describe_images(images, epochs)
    no_animal = images[images.animal.isna()]
    no_points = images[~images.image_id.isin(points.image_id)]
    unmatched = images[images.environment.isna()].drop_duplicates("video")
    unseen = images[images["view"] == "unknown"].drop_duplicates("video")
    notes = pd.concat(
        [
            no_animal[["path"]].assign(problem="no single animal", detail=""),
            no_points[["path"]].assign(problem="no shared keypoints", detail=""),
            unmatched[["path"]].assign(
                problem="environment unknown", detail=unmatched.video
            ),
            unseen[["path"]].assign(problem="view not recorded", detail=unseen.video),
        ]
    )
    report = pd.concat([report, notes], ignore_index=True)
    usable = images.animal.notna() & images.image_id.isin(points.image_id)
    images = images[usable].reset_index(drop=True)
    points = points[points.image_id.isin(images.image_id)]

    config = load_split_config()
    images = assign_splits(images, config)
    validate_splits(images, config)
    require_training(images, set(added.image_id))
    images = copy_images(images, out / "images")

    sources.to_parquet(out / "sources.parquet")
    images.to_parquet(out / "images.parquet")
    points.to_parquet(out / "points.parquet")
    conflicts.to_csv(out / "conflicts.csv", index=False)
    report.to_csv(out / "report.csv", index=False)
    export_coco(out, images, points, ["train", "val"])
    return images


def read_dataset(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Images, points and conflicts of a built dataset, with the present point names.

    Always read the tables through here. A dataset that was built with other names would
    otherwise lose those points without a message when names are compared.
    """
    images = pd.read_parquet(out / "images.parquet")
    points = pd.read_parquet(out / "points.parquet")
    conflicts = pd.read_csv(out / "conflicts.csv")
    for table in (points, conflicts):
        now = {name: canonical_name(name) for name in table.keypoint.unique()}
        table["keypoint"] = table.keypoint.map(now)
    return images, points, conflicts


def summarize(out: Path) -> str:
    """Counts per split, animal, environment and keypoint."""
    images, points, conflicts = read_dataset(out)
    report = pd.read_csv(out / "report.csv")
    counts = images.groupby("split").agg(
        images=("image_id", "size"), animals=("animal", "nunique")
    )
    labelled = points.merge(images[["image_id", "split"]], on="image_id")
    environment = images.environment.fillna("unknown")
    parts = {
        "Splits": counts,
        "Images per environment": pd.crosstab(environment, images.split),
        "Labels per keypoint": pd.crosstab(labelled.keypoint, labelled.split),
        "Images per animal": images.groupby("animal").size().sort_values()[::-1],
        "Problems": report.problem.value_counts(),
    }
    text = [f"{title}\n{table.to_string()}" for title, table in parts.items()]
    disputed = conflicts.drop_duplicates(["image_id", "keypoint"])
    text.append(f"Points left out because labels disagree: {len(disputed)}")
    return "\n\n".join(text)
