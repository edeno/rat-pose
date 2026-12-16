"""The settings that differ between labs: where the files are and who labelled."""

import os
from pathlib import Path

import yaml


def lab_settings() -> dict:
    """Read ``lab.yaml`` in the working folder, or the file named by ``RAT_POSE_LAB``.

    Raises
    ------
    FileNotFoundError
        If there is no such file. ``lab.example.yaml`` shows what goes in it.
    """
    path = Path(os.environ.get("RAT_POSE_LAB", "lab.yaml"))
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Copy lab.example.yaml and edit it."
        )
    return yaml.safe_load(path.read_text())


def source_roots() -> list[Path]:
    """The folders that hold the lab's DeepLabCut projects."""
    return [Path(root) for root in lab_settings()["projects"]]


def labeller_name(alias: str) -> str:
    """The name that a labeller uses in project folders."""
    return lab_settings()["labellers"][alias]
