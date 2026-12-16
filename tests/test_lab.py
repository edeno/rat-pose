"""The settings that differ between labs."""

from pathlib import Path

import pytest
import yaml

from rat_pose.lab import lab_settings, labeller_name, source_roots


def test_settings_come_from_the_lab_file():
    assert source_roots() == [Path("/made/up")]
    assert labeller_name("labeller1") == "ab12"


def test_a_missing_lab_file_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("RAT_POSE_LAB", str(tmp_path / "none.yaml"))
    with pytest.raises(FileNotFoundError, match="lab.example.yaml"):
        lab_settings()


def test_the_example_has_every_setting_the_code_reads():
    repo = Path(__file__).parents[1]
    example = yaml.safe_load((repo / "lab.example.yaml").read_text())
    assert isinstance(example["projects"], list)
    assert isinstance(example["project_videos"], list)
    assert {"raw", "analysis", "videos"} <= example.keys()
    names = yaml.safe_load((repo / "src/rat_pose/keypoints.yaml").read_text())
    assert names["by_scorer"].keys() == example["labellers"].keys()
