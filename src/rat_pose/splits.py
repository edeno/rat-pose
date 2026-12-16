"""Assign whole animals and environments to train, validation and test."""

from importlib.resources import files

import pandas as pd
import yaml

TEST = ("test_new_rig", "test_new_animal")


class SplitError(ValueError):
    """Raised when data that must stay apart is shared between splits."""


def load_split_config() -> dict[str, list[str]]:
    """Read the held-out animals and environments from ``splits.yaml``."""
    return yaml.safe_load(files(__package__).joinpath("splits.yaml").read_text())


def assign_splits(images: pd.DataFrame, config: dict[str, list[str]]) -> pd.DataFrame:
    """Add a ``split`` column. ``images`` needs animal, environment and view.

    Raises
    ------
    SplitError
        If an environment is not listed in ``config``. It could be another spelling of
        a held-out one.
    """
    known = {*config["test_new_rig"], *config["other_rigs"]}
    unknown = set(images.environment.dropna()) - known
    if unknown:
        raise SplitError(f"environments not in splits.yaml: {sorted(unknown)}")
    split = pd.Series("train", index=images.index)
    split[images.animal.isin(config["val"])] = "val"
    split[images.animal.isin(config["test_new_animal"])] = "test_new_animal"
    split[images.environment.isin(config["test_new_rig"])] = "test_new_rig"
    left_out = images.animal.isin(config["excluded"]) | (images["view"] != "top")
    split[left_out] = "excluded"
    return images.assign(split=split)


def hold_out_practice_rigs(
    images: pd.DataFrame, config: dict[str, list[str]]
) -> pd.DataFrame:
    """Move the training images of the practice rigs to ``val``.

    The rats themselves may stay in training through videos from other rigs, so this
    tests new rigs and not new animals.

    Raises
    ------
    SplitError
        If a video has images on both sides.
    """
    unnamed = images.environment.isna() & images.animal.isin(config["practice_unnamed"])
    practice = images.environment.isin(config["practice_new_rig"]) | unnamed
    split = images.split.mask(practice & (images.split == "train"), "val")
    used = split.isin(["train", "val"])
    per_video = pd.DataFrame({"video": images.all_videos, "side": split})[used]
    _require_one_side(per_video.explode("video"), "video")
    return images.assign(split=split)


def validate_splits(images: pd.DataFrame, config: dict[str, list[str]]) -> None:
    """Check that nothing leaks between train, validation and test.

    Raises
    ------
    SplitError
        If an image, video or animal is on both sides of a split. Animals from a
        ``may_span`` environment may also be in train.
    """
    used = images[images.split != "excluded"]
    if used.image_id.duplicated().any():
        raise SplitError("an image appears more than once")
    side = used.split.where(~used.split.isin(TEST), "test")
    per_video = pd.DataFrame({"video": used.all_videos, "side": side}).explode("video")
    _require_one_side(per_video, "video")

    spanning = used.environment.isin(config["may_span"])
    _require_one_side(used[~spanning].assign(side=side), "animal")
    if set(used.animal[spanning]) & set(used.animal[used.split == "val"]):
        raise SplitError("an animal is in both val and test")


def _require_one_side(table: pd.DataFrame, column: str) -> None:
    sides = table.groupby(column).side.nunique()
    leaked = sides.index[sides > 1].tolist()
    if leaked:
        raise SplitError(f"{column} shared between splits: {leaked[:10]}")
