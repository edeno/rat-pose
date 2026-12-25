"""Frames picked for people to label, and the labels read back."""

import json
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import FPS, ONE_CSV, doubts_of, save_tracks

from rat_pose import labelling
from rat_pose.clip import COLORS
from rat_pose.keypoints import KEYPOINTS

pytest.importorskip("tables")


def test_label_frames_are_half_doubtful_and_apart():
    doubts = doubts_of(("tailBase", 6000, 8999, "missing"))
    frames = labelling.choose_label_frames(doubts, 60_000, FPS, 20)
    assert len(frames) == 20 and frames == sorted(frames)
    assert np.diff(frames).min() >= labelling.APART_SECONDS * FPS
    assert sum(6000 <= f < 9000 for f in frames) >= 10
    assert frames == labelling.choose_label_frames(doubts, 60_000, FPS, 20)
    assert len(labelling.choose_label_frames(doubts_of(), 200, FPS, 20)) < 3


def test_picked_frames_become_labels_once_checked(tracked, tmp_path, monkeypatch):
    monkeypatch.setattr(labelling, "APART_SECONDS", 1)  # the video lasts 8
    video, size, _, summary = tracked
    project = tmp_path / "to-label"
    count = labelling.pick_frames([summary], project, 2)
    folder = project / "labeled-data" / video.stem
    images = sorted(folder.glob("*.png"))
    assert count == len(images) == 2
    for image in images:  # the right frame was saved
        level = cv2.imread(str(image)).mean()
        assert level == pytest.approx(int(image.stem.removeprefix("img")), abs=2)
    labels = pd.read_hdf(folder / "CollectedData_draft.h5")
    assert labels.columns.names == ["scorer", "bodyparts", "coords"]
    assert labels.index[0] == ("labeled-data", video.stem, images[0].name)

    for place in (project, shutil.copytree(project, tmp_path / "copied")):
        with pytest.raises(ValueError, match="--checked"):
            labelling.read_labels([place], "ratX")
    csv = folder / "CollectedData_draft.csv"
    drafted = csv.read_text()
    table, points = labelling.read_labels([project], "ratX", checked=True)
    assert len(table) == 2
    move_one_point(csv)
    table, points = labelling.read_labels([project], "ratX")
    assert table.as_drafted.tolist() == [False, True]
    csv.write_text(drafted)
    table, points = labelling.read_labels([project], "ratX", checked=True)
    assert set(table.animal) == {"ratX"} and len(table) == 2
    assert table[["width", "height"]].iloc[0].tolist() == list(size)
    assert (points.state == "placed").all() and "nose" not in set(points.keypoint)
    tail = points[points.keypoint == "tailBase"]
    assert tail.x.tolist() == [100.0 + KEYPOINTS.index("tailBase")] * 2


def move_one_point(csv):
    """Correct the first drafted frame, as a person would in DeepLabCut."""
    labels = pd.read_csv(csv, header=[0, 1, 2], index_col=[0, 1, 2])
    labels.iloc[0, 0] += 3
    labels.to_csv(csv)


def test_drafted_label_is_the_track_of_the_saved_frame(tracked, tmp_path, monkeypatch):
    monkeypatch.setattr(labelling, "APART_SECONDS", 1)
    video, _, table, summary = tracked
    table = table.assign(x=table.x + table.image_id)  # the track moves one px a frame
    save_tracks(table, tmp_path / "out_filtered.h5")
    labelling.pick_frames([summary], tmp_path / "p", 3)
    labels = pd.read_hdf(
        tmp_path / "p/labeled-data" / video.stem / "CollectedData_draft.h5"
    )
    frames = [
        int(name.removeprefix("img").removesuffix(".png")) for *_, name in labels.index
    ]
    drafted = labels["draft"].columns.get_level_values("bodyparts").unique()
    assert set(drafted) == set(COLORS)
    for name in set(drafted) - {"nose"}:  # the nose was never found
        base = 100.0 + KEYPOINTS.index(name)
        assert labels["draft", name, "x"].tolist() == [base + f for f in frames]
        assert (labels["draft", name, "y"] == 120).all()


def test_a_frame_without_a_draft_does_not_hide_that_the_others_are_unchecked(
    tracked, tmp_path, monkeypatch
):
    """Hard videos have many frames in which the model is sure of nothing."""
    monkeypatch.setattr(labelling, "APART_SECONDS", 1)
    video, _, table, summary = tracked
    blind = table.image_id < 120
    table.loc[blind, ["x", "y"]] = np.nan
    save_tracks(table, tmp_path / "out_filtered.h5")
    labelling.pick_frames([summary], tmp_path / "p", 6)
    drafts = json.loads((tmp_path / "p" / labelling.DRAFTED).read_text())[video.stem]
    assert 0 < len(drafts) < 6
    with pytest.raises(ValueError, match="--checked"):
        labelling.read_labels([tmp_path / "p"], "ratX")


def test_corrected_hips_of_a_picked_project_are_taught(tracked, tmp_path, monkeypatch):
    monkeypatch.setattr(labelling, "APART_SECONDS", 1)
    labelling.pick_frames([tracked[-1]], tmp_path / "p", 2)
    _, points = labelling.read_labels([tmp_path / "p"], "ratX", checked=True)
    assert {"hindJointL", "hindJointR"} <= set(points.keypoint)
    assert labelling.outdated(points).empty


def test_labels_of_two_people_in_one_folder_are_explained(
    tracked, tmp_path, monkeypatch
):
    monkeypatch.setattr(labelling, "APART_SECONDS", 1)
    labelling.pick_frames([tracked[-1]], tmp_path / "p", 2)
    (draft,) = tmp_path.glob("p/labeled-data/*/CollectedData_draft.csv")
    shutil.copyfile(draft, draft.with_name("CollectedData_Ann.csv"))
    with pytest.raises(ValueError, match="Ann.*draft.*keep one"):
        labelling.read_labels([tmp_path / "p"], "ratX")


def test_a_project_is_made_whole_or_not_at_all(tracked, tmp_path):
    video, *_, summary = tracked
    project = tmp_path / "p"
    newer = tmp_path / "newer_summary.json"
    details = json.loads(summary.read_text())
    newer.write_text(json.dumps(details | {"version": "m-2"}))
    with pytest.raises(ValueError, match="twice.*m-1.*m-2"):
        labelling.pick_frames([summary, newer], project, 4)
    with pytest.raises(ValueError, match="2 videos"):
        labelling.pick_frames([summary, newer], project, 1)
    (tmp_path / "day2").mkdir()
    twin = tmp_path / "day2" / video.name
    shutil.copyfile(video, twin)
    newer.write_text(json.dumps(details | {"video": str(twin)}))
    with pytest.raises(ValueError, match="a project for each"):
        labelling.pick_frames([summary, newer], project, 4)
    summary.write_text(json.dumps(details | {"video": "/gone/a.mp4"}))
    with pytest.raises(ValueError, match="/gone/a.mp4"):
        labelling.pick_frames([summary], project, 2)
    assert not project.exists()


def test_an_unknown_point_name_is_explained(projects):
    csv = projects / ONE_CSV
    csv.write_text(csv.read_text().replace("tailBase", "rump"))
    with pytest.raises(ValueError, match="'rump'.*tailBase"):
        labelling.read_labels([projects / "one"], "ratA")


def test_labels_that_cannot_be_used_stop_the_run(projects):
    (projects / "one/labeled-data/20230101_ratA_02_r1/img2.png").unlink()
    with pytest.raises(ValueError, match="missing image"):
        labelling.read_labels([projects / "one"], "ratA")


def test_the_same_frame_in_two_projects_is_refused(projects):
    with pytest.raises(ValueError, match="labelled twice"):
        labelling.read_labels([projects / "one", projects / "two"], "ratA")
