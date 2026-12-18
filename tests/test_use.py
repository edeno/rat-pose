"""Commands for people's own recordings, without a trained model."""

import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from rat_pose import predict, use
from rat_pose.cli import build_parser
from rat_pose.clip import choose_moments, write_clip
from rat_pose.keypoints import KEYPOINTS
from rat_pose.model import Model, save_model
from rat_pose.scene import load_with_scene, spread_frames
from rat_pose.tracks import DOUBT_COLUMNS, to_dlc
from rat_pose.train import build_config

pytest.importorskip("tables")
FPS = 30


def doubts_of(*rows):
    return pd.DataFrame(rows, columns=DOUBT_COLUMNS)


def test_moments_start_with_the_worst():
    doubts = doubts_of(
        ("tailBase", 500, 560, "missing"),
        ("redLED_C", 520, 560, "missing"),
        ("tailBase", 2000, 2050, "filled"),
        ("nose", 1000, 1300, "missing"),  # not a main point
    )
    moments = choose_moments(doubts, 3000, 100)
    assert moments["most doubtful"] <= 500 and moments["most doubtful"] + 100 > 560
    second = moments["second most doubtful"]
    assert second <= 2000 and second + 100 > 2050
    assert choose_moments(doubts_of(), 50, 100) == {"whole video": 0}


def test_label_frames_are_half_doubtful_and_apart():
    doubts = doubts_of(("tailBase", 6000, 8999, "missing"))
    frames = use.choose_label_frames(doubts, 60_000, FPS, 20)
    assert len(frames) == 20 and frames == sorted(frames)
    assert np.diff(frames).min() >= use.APART_SECONDS * FPS
    assert sum(6000 <= f < 9000 for f in frames) >= 10
    assert frames == use.choose_label_frames(doubts, 60_000, FPS, 20)
    assert len(use.choose_label_frames(doubts_of(), 200, FPS, 20)) < 3


@pytest.fixture
def tracked(tmp_path):
    """A video whose brightness gives the frame number, and its saved tracks."""
    video = tmp_path / "20300101_ratX_02_r1.mp4"
    n, size = 240, (320, 240)
    command = f"ffmpeg -y -v error -f rawvideo -pix_fmt bgr24 -s 320x240 -r {FPS} -i -"
    command += f" -c:v libx264 -qp 0 -pix_fmt yuv444p {video}"
    frames = np.ones((n, 240, 320, 3), np.uint8) * np.arange(n)[:, None, None, None]
    subprocess.run(command.split(), input=frames.astype(np.uint8).tobytes(), check=True)
    table = pd.concat(
        pd.DataFrame(
            {
                "image_id": range(n),
                "keypoint": k,
                "x": 100.0 + i,
                "y": 120.0,
                "confidence": 0.9,
            }
        )
        for i, k in enumerate(KEYPOINTS)
    )
    table.loc[(table.keypoint == "nose"), ["x", "y"]] = np.nan
    stem = tmp_path / "out"
    to_dlc(table, "RatPose_m-1").to_hdf(
        f"{stem}_filtered.h5", key="df_with_missing", format="table", mode="w"
    )
    doubts_of().to_csv(f"{stem}_doubts.csv", index=False)
    summary = tmp_path / "out_summary.json"
    details = {"video": str(video), "frames": n, "fps": FPS}
    summary.write_text(json.dumps(details))
    return video, size, table, summary


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A model whose rat stands still, so that only the handling of files is real."""

    def track_video(video, *_):
        n = predict.count_frames(video)
        place = {k: (100.0 + i, 120.0) for i, k in enumerate(KEYPOINTS)}
        return pd.DataFrame(
            [(i, k, *xy, 0.9) for k, xy in place.items() for i in range(n)],
            columns=["image_id", "keypoint", "x", "y", "confidence"],
        )

    monkeypatch.setattr(predict, "track_video", track_video)
    return Model(tmp_path, {"name": "m", "md5": {"pose.pt": "1", "finder.pt": "2"}})


def test_track_writes_every_file_for_a_raw_recording(
    tracked, model, tmp_path, monkeypatch
):
    raw = tmp_path / "20300101_ratX_02_r1.h264"
    (video,) = tmp_path.glob("*_r1.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-c", "copy", str(raw)], check=True
    )
    with pytest.raises(ValueError, match="--fps"):
        use.track(model, raw, tmp_path / "results", "cpu")
    monkeypatch.chdir(tmp_path)
    files = use.track(model, Path(raw.name), tmp_path / "results", "cpu", fps=50)
    assert set(files.values()) == set((tmp_path / "results").iterdir())
    details = json.loads(files["summary"].read_text())
    assert (details["fps"], details["frames"]) == (50, 240)
    assert details["video"] == str(raw)  # so that another folder can find it
    for name in ("raw", "filtered"):
        assert len(pd.read_hdf(files[name])) == 240


def test_clip_has_every_frame(tracked, tmp_path):
    video, _, table, _ = tracked
    out = tmp_path / "clip.mp4"
    write_clip(out, video, table, {"a": 10, "b": 100}, 20, FPS, body=60)
    film = cv2.VideoCapture(str(out))
    assert int(film.get(cv2.CAP_PROP_FRAME_COUNT)) == 40


def test_picked_frames_become_labels_once_checked(tracked, tmp_path, monkeypatch):
    monkeypatch.setattr(use, "APART_SECONDS", 1)  # the video lasts 8
    video, size, _, summary = tracked
    project = tmp_path / "to-label"
    count = use.pick_frames([summary], project, 2)
    folder = project / "labeled-data" / video.stem
    images = sorted(folder.glob("*.png"))
    assert count == len(images) == 2
    for image in images:  # the right frame was saved
        level = cv2.imread(str(image)).mean()
        assert level == pytest.approx(int(image.stem.removeprefix("img")), abs=2)
    labels = pd.read_hdf(folder / "CollectedData_draft.h5")
    assert labels.columns.names == ["scorer", "bodyparts", "coords"]
    assert labels.index[0] == ("labeled-data", video.stem, images[0].name)

    with pytest.raises(ValueError, match="nobody has checked"):
        use.read_labels([project], "ratX")
    csv = folder / "CollectedData_draft.csv"
    os.utime(csv, ns=(1, csv.stat().st_mtime_ns + 1))  # saved again
    table, points = use.read_labels([project], "ratX")
    assert set(table.animal) == {"ratX"} and len(table) == 2
    assert table[["width", "height"]].iloc[0].tolist() == list(size)
    assert (points.state == "placed").all() and "nose" not in set(points.keypoint)
    tail = points[points.keypoint == "tailBase"]
    assert tail.x.tolist() == [100.0 + KEYPOINTS.index("tailBase")] * 2


def test_labels_that_cannot_be_used_stop_the_run(projects):
    (projects / "one/labeled-data/20230101_ratA_02_r1/img2.png").unlink()
    with pytest.raises(ValueError, match="missing image"):
        use.read_labels([projects / "one"], "ratA")


def test_the_same_frame_in_two_projects_is_refused(projects):
    with pytest.raises(ValueError, match="labelled twice"):
        use.read_labels([projects / "one", projects / "two"], "ratA")


def test_labelled_frames_get_the_empty_scene_of_their_recording(
    tracked, tmp_path, monkeypatch
):
    monkeypatch.setattr(use, "APART_SECONDS", 1)
    video, size, _, summary = tracked
    raw = tmp_path / "raw" / f"{video.stem}.h264"  # cannot be rewound
    raw.parent.mkdir()
    command = f"ffmpeg -v error -i {video} -c copy {raw}"
    subprocess.run(command.split(), check=True)
    use.pick_frames([summary], tmp_path / "p", 2)
    drafts = tmp_path / "p/labeled-data" / video.stem / "CollectedData_draft.csv"
    os.utime(drafts, ns=(1, 1))
    images, _ = use.read_labels([tmp_path / "p"], "ratX")
    settings = tmp_path / "p/config.yaml"
    for number, film in enumerate((video, raw)):
        settings.write_text(yaml.safe_dump({"video_sets": {str(film): {}}}))
        (folder := tmp_path / f"work{number}").mkdir()
        shown, unknown = use.add_empty_scene(images, folder)
        assert unknown == 0
        assert list(folder.glob("*.mp4")) == []
        assert shown.image_id.tolist() == images.image_id.tolist()
        for plain, path in zip(images.path, shown.path, strict=True):
            picture = load_with_scene(path, "BGR")
            np.testing.assert_array_equal(picture[..., :3], cv2.imread(plain))
            # the video gets steadily brighter, so no typical picture fits exactly
            assert picture[..., 3].any()
    settings.write_text(yaml.safe_dump({"video_sets": {"/gone/other.mp4": {}}}))
    with pytest.raises(ValueError, match="video_sets"):
        use.add_empty_scene(images, tmp_path / "work0")


def test_adapting_also_teaches_the_finder_unless_it_is_kept(
    projects, tmp_path, monkeypatch
):
    build_config(tmp_path / "run", 1, 0, None)
    for part in ("pose", "finder"):
        (tmp_path / f"{part}.pt").write_text(f"shared {part}")
    shared = save_model(
        tmp_path / "m-1",
        "m-1",
        tmp_path / "run/train/pytorch_config.yaml",
        tmp_path / "pose.pt",
        tmp_path / "finder.pt",
    )
    taught = {}

    def continue_part(part):
        def run(folder, coco, config, start, rate, seed=0, device=None):
            assert Path(start).read_text() == f"shared {part}"
            taught[part] = {i["file_name"] for i in coco["images"]}
            folder.mkdir()
            (folder / "new.pt").write_text(f"adapted {part}")
            return folder / "new.pt"

        return run

    monkeypatch.setattr(use, "adapt_pose", continue_part("pose"))
    monkeypatch.setattr(use, "adapt_finder", continue_part("finder"))
    new = use.adapt(shared, [projects / "one"], "ratA", tmp_path / "m-2", "cpu")
    assert new.pose.read_text() == "adapted pose"
    assert new.finder.read_text() == "adapted finder"
    assert len(taught["finder"]) == len(taught["pose"]) == 2
    assert new.info["settings"]["finder_steps"] == use.FINDER_STEPS

    kept = use.adapt(
        shared, [projects / "one"], "ratA", tmp_path / "m-3", "cpu", keep_finder=True
    )
    assert kept.pose.read_text() == "adapted pose"
    assert kept.finder.read_text() == "shared finder"
    assert kept.info["settings"]["finder_steps"] == 0


def test_commands_parse():
    parse = build_parser().parse_args
    assert parse(["track", "m", "a.mp4", "b.mp4", "--out", "o"]).gpu is None
    assert parse(["pick-frames", "p", "a.json"]).frames == 20
    adapt = parse(["adapt", "m", "p", "--animal", "r", "--out", "o"])
    assert adapt.seed == 0 and not adapt.keep_finder


def test_drafted_label_is_the_track_of_the_saved_frame(tracked, tmp_path, monkeypatch):
    monkeypatch.setattr(use, "APART_SECONDS", 1)
    video, _, table, summary = tracked
    table = table.assign(x=table.x + table.image_id)  # the track moves one px a frame
    stem = tmp_path / "out"
    to_dlc(table, "RatPose_m-1").to_hdf(
        f"{stem}_filtered.h5", key="df_with_missing", format="table", mode="w"
    )
    use.pick_frames([summary], tmp_path / "p", 3)
    labels = pd.read_hdf(
        tmp_path / "p/labeled-data" / video.stem / "CollectedData_draft.h5"
    )
    frames = [
        int(name.removeprefix("img").removesuffix(".png")) for *_, name in labels.index
    ]
    base = 100.0 + KEYPOINTS.index("tailBase")
    assert labels["draft", "tailBase", "x"].tolist() == [base + f for f in frames]


def test_track_writes_raw_and_filtered_and_checks_the_frame_count(
    tracked, tmp_path, monkeypatch
):
    video, _, table, _ = tracked
    raw = table.assign(confidence=np.where(table.image_id == 7, 0.1, 0.9))
    monkeypatch.setattr(predict, "track_video", lambda *a: raw)
    model = Model(tmp_path, {"name": "m", "md5": {"pose.pt": "1", "finder.pt": "2"}})
    files = use.track(model, video, tmp_path / "o", "cpu", clip=False)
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
    files = use.track(model, video, tmp_path / "o3", "cpu", clip=False)
    assert json.loads(files["summary"].read_text())["frames_without_scene"] == 12
    assert "empty scene unknown in 12 frames" in use.report(files)
    monkeypatch.setattr(predict, "track_video", lambda *a: raw[raw.image_id < 239])
    with pytest.raises(RuntimeError, match="239 of 240"):
        use.track(model, video, tmp_path / "o2", "cpu", clip=False)


def test_scene_frames_are_spread_over_the_whole_video(tracked):
    frames = spread_frames(tracked[0], 5)
    assert frames.mean(axis=(1, 2, 3)) == pytest.approx([0, 59, 119, 179, 239], abs=2)
