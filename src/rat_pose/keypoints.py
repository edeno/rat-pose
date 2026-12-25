"""The shared keypoint list and the source names that map onto it."""

from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path

import pandas as pd
import yaml

from rat_pose.lab import labeller_name

_SPEC = yaml.safe_load(files(__package__).joinpath("keypoints.yaml").read_text())

KEYPOINTS: tuple[str, ...] = tuple(k["name"] for k in _SPEC["keypoints"])
HEAD: frozenset[str] = frozenset(
    k["name"] for k in _SPEC["keypoints"] if k["part"] == "head"
)
LEDS: frozenset[str] = frozenset(k for k in KEYPOINTS if "LED" in k)
_CANONICAL = {
    alias: k["name"]
    for k in _SPEC["keypoints"]
    for alias in (k["name"], *k.get("aliases", []))
}
_BY_SCORER = _SPEC["by_scorer"]
_DROPPED = frozenset(_SPEC["dropped"])
RETIRED: frozenset[str] = frozenset(_SPEC["retired"])
STANDARD: tuple[str, ...] = tuple(k for k in KEYPOINTS if k not in RETIRED)
OTHER_SPOT: dict[str, frozenset[str]] = {
    rig: frozenset(names) for rig, names in _SPEC["other_spot"].items()
}
REDEFINED: frozenset[str] = frozenset(_SPEC["redefined"])


def canonical_name(source_name: str, project: str = "") -> str | None:
    """Return the shared name for a project's keypoint, or None if it is dropped.

    ``project`` is the DeepLabCut project folder. Some names depend on who made it.

    Raises
    ------
    KeyError
        If the name is neither mapped nor dropped in ``keypoints.yaml``.
    """
    if source_name in _DROPPED:
        return None
    for alias, names in _BY_SCORER.items() if project else ():
        if source_name in names and f"-{labeller_name(alias)}-" in Path(project).name:
            source_name = names[source_name]
    if source_name not in _CANONICAL:
        raise KeyError(f"{source_name!r} is not mapped or dropped in keypoints.yaml")
    return _CANONICAL[source_name]


def unknown_names(source_names: Iterable[str]) -> list[str]:
    """The names that ``canonical_name`` would refuse."""
    return sorted(set(source_names) - set(_CANONICAL) - _DROPPED)


def name_points(table: pd.DataFrame) -> pd.DataFrame:
    """Add the shared ``keypoint`` of each source label, without the dropped points.

    ``table`` needs the columns source_keypoint and source_project.
    """
    named = ["source_keypoint", "source_project"]
    names = table[named].drop_duplicates()
    names = names.assign(
        keypoint=[canonical_name(*row) for row in names.itertuples(index=False)]
    )
    table = table.merge(names, on=named, how="left", validate="many_to_one")
    return table.dropna(subset="keypoint")
