"""Tracking a recording, with a model that needs no weights."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rat_pose import predict, tracking

pytest.importorskip("tables")


def test_track_writes_every_file_for_a_raw_recording(
    tracked, model, tmp_path, monkeypatch
):
    raw = tmp_path / "20300101_ratX_02_r1.h264"
    (video,) = tmp_path.glob("*_r1.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-c", "copy", str(raw)], check=True
    )
    with pytest.raises(ValueError, match="--fps"):
        tracking.track(model, raw, tmp_path / "results", "cpu")
    monkeypatch.chdir(tmp_path)
    files = tracking.track(model, Path(raw.name), tmp_path / "results", "cpu", fps=50)
    assert set(files.values()) == set((tmp_path / "results").iterdir())
    details = json.loads(files["summary"].read_text())
    assert (details["fps"], details["frames"]) == (50, 240)
    assert details["video"] == str(raw)  # so that another folder can find it
    for name in ("raw", "filtered"):
        assert len(pd.read_hdf(files[name])) == 240


def test_track_writes_raw_and_filtered_and_checks_the_frame_count(
    tracked, model, tmp_path, monkeypatch
):
    video, _, table, _ = tracked
    raw = table.assign(confidence=np.where(table.image_id == 7, 0.1, 0.9))
    monkeypatch.setattr(predict, "track_video", lambda *a: raw)
    files = tracking.track(model, video, tmp_path / "o", "cpu", clip=False)
    assert sorted(files) == ["doubts", "filtered", "raw", "summary"]
    assert files["raw"].name == f"{video.stem}RatPose_{model.version}.h5"
    read = {
        k: pd.read_hdf(files[k]).droplevel("scorer", axis=1)
        for k in ("raw", "filtered")
    }
    assert read["raw"].loc[7, ("tailBase", "likelihood")] == pytest.approx(0.1)
    assert read["filtered"].loc[7, ("tailBase", "likelihood")] == pytest.approx(
        0.9
    )  # filled
    details = json.loads(files["summary"].read_text())
    assert details["version"] == model.version
    assert "frames_without_scene" not in details  # this model does not look at it
    raw.attrs["frames_without_scene"] = 12
    files = tracking.track(model, video, tmp_path / "o3", "cpu", clip=False)
    assert json.loads(files["summary"].read_text())["frames_without_scene"] == 12
    assert "empty scene unknown in 12 frames" in tracking.report(files)
    monkeypatch.setattr(predict, "track_video", lambda *a: raw[raw.image_id < 239])
    with pytest.raises(RuntimeError, match="239 of 240"):
        tracking.track(model, video, tmp_path / "o2", "cpu", clip=False)


def test_damage_in_a_raw_recording_is_reported(model, tmp_path):
    """Nothing in such a file says how many frames it should have."""
    whole = tmp_path / "20300101_ratX_04_r2.h264"
    command = "ffmpeg -v error -f lavfi -i testsrc=size=320x240:rate=30:duration=8"
    command += f" -pix_fmt yuv420p -c:v libx264 -bf 0 {whole}"
    subprocess.run(command.split(), check=True)
    data = bytearray(whole.read_bytes())
    middle = len(data) // 2
    data[middle : middle + len(data) // 8] = bytes(len(data) // 8)
    broken = tmp_path / "20300101_ratX_06_r3.h264"
    broken.write_bytes(data)
    said = {}
    for file in (whole, broken):
        files = tracking.track(model, file, tmp_path / "o", "cpu", clip=False, fps=30)
        said[file] = tracking.report(files), json.loads(files["summary"].read_text())
    assert "240 frames, 0:08 at 30 frames a second" in said[whole][0]
    assert not said[whole][1]["damaged"] and "DAMAGED" not in said[whole][0]
    assert said[broken][1]["damaged"] and "DAMAGED" in said[broken][0]
    assert said[broken][1]["frames"] < 240

    empty = tmp_path / "empty.h264"
    empty.touch()
    with pytest.raises(ValueError, match="empty.h264 cannot be read"):
        tracking.track(model, empty, tmp_path / "o", "cpu", fps=30)


def test_a_given_frame_rate_counts_for_every_recording(tracked, model, tmp_path):
    """A container made without the true rate states a wrong one."""
    files = tracking.track(model, tracked[0], tmp_path / "a", "cpu", clip=False, fps=15)
    assert "240 frames, 0:16 at 15 frames a second" in tracking.report(files)
    files = tracking.track(model, tracked[0], tmp_path / "b", "cpu", clip=False)
    assert "240 frames, 0:08 at 30 frames a second" in tracking.report(files)


def test_results_of_another_video_are_not_overwritten(tracked, model, tmp_path):
    video = tracked[0]
    (tmp_path / "day2").mkdir()
    other = tmp_path / "day2" / video.name
    shutil.copyfile(video, other)
    files = tracking.track(model, video, tmp_path / "o", "cpu", clip=False)
    tracking.track(model, video, tmp_path / "o", "cpu", clip=False)  # again is fine
    with pytest.raises(ValueError, match="another --out"):
        tracking.track(model, other, tmp_path / "o", "cpu", clip=False)
    assert json.loads(files["summary"].read_text())["video"] == str(video)
