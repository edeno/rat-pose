"""The shared keypoint list and the source names that map onto it."""

from importlib.resources import files
from pathlib import Path

import yaml

from rat_pose.lab import labeller_name

_SPEC = yaml.safe_load(files(__package__).joinpath("keypoints.yaml").read_text())

KEYPOINTS: tuple[str, ...] = tuple(k["name"] for k in _SPEC["keypoints"])
HEAD: frozenset[str] = frozenset(
    k["name"] for k in _SPEC["keypoints"] if k["part"] == "head"
)
LEDS: frozenset[str] = frozenset(k for k in KEYPOINTS if "LED" in k)
SWAP_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (i, KEYPOINTS.index(k[:-1] + "R"))
    for i, k in enumerate(KEYPOINTS)
    if k.endswith("L")
)
_CANONICAL = {
    alias: k["name"]
    for k in _SPEC["keypoints"]
    for alias in (k["name"], *k.get("aliases", []))
}
_BY_SCORER = _SPEC["by_scorer"]
_DROPPED = frozenset(_SPEC["dropped"])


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
    for alias, names in _BY_SCORER.items():
        if source_name in names and f"-{labeller_name(alias)}-" in Path(project).name:
            source_name = names[source_name]
    if source_name not in _CANONICAL:
        raise KeyError(f"{source_name!r} is not mapped or dropped in keypoints.yaml")
    return _CANONICAL[source_name]
