"""The commands, and what they tell people."""

import shutil

import pytest
from conftest import ONE_CSV

from rat_pose import cli
from rat_pose.cli import build_parser

pytest.importorskip("tables")


def test_commands_parse():
    parse = build_parser().parse_args
    assert parse(["track", "m", "a.mp4", "b.mp4", "--out", "o"]).gpu is None
    assert parse(["pick-frames", "p", "a.json"]).frames == 20
    adapt = parse(["adapt", "m", "p", "--animal", "r", "--out", "o"])
    assert adapt.seed == 0 and not adapt.keep_finder and adapt.tracked is None
    tracks = ["--tracked", "a.json", "b.json"]
    alone = parse(["adapt", "m", *tracks, "--animal", "r", "--out", "o"])
    assert alone.projects == [] and alone.frames == 50


@pytest.mark.parametrize(
    ("given", "told"),
    [
        (["m"], "one of them"),
        (["m", "p", "--tracked", "a.json"], "one of them"),
        (["m", "--tracked", "a.json", "--keep-finder"], "leave out --keep-finder"),
    ],
)
def test_adapt_takes_labels_or_tracks_and_not_both(given, told, monkeypatch, capsys):
    rest = ["--animal", "r", "--out", "o"]
    monkeypatch.setattr("sys.argv", ["rat-pose", "adapt", *given, *rest])
    with pytest.raises(SystemExit):
        cli.main()
    assert told in capsys.readouterr().err


def run_command(monkeypatch, *words):
    monkeypatch.setattr("sys.argv", ["rat-pose", *map(str, words)])
    monkeypatch.setattr(cli, "use_gpu", lambda number: "cpu")
    cli.main()


def test_one_unreadable_video_does_not_stop_the_others(
    tracked, model, tmp_path, monkeypatch, capsys
):
    video, out = tracked[0], tmp_path / "o"
    monkeypatch.setattr("rat_pose.model.load_model", lambda folder: model)
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video")
    with pytest.raises(SystemExit, match="bad.mp4 should have"):
        run_command(monkeypatch, "track", "m", bad, video, "--out", out, "--no-clip")
    assert "240 frames" in capsys.readouterr().out
    (tmp_path / "day2").mkdir()
    twin = tmp_path / "day2" / video.name
    shutil.copyfile(video, twin)
    with pytest.raises(SystemExit):
        run_command(monkeypatch, "track", "m", video, twin, "--out", out)
    assert "same file name" in capsys.readouterr().err


def test_adapt_says_what_was_learned(
    projects, shared, taught, tmp_path, monkeypatch, capsys
):
    csv = projects / ONE_CSV
    text = csv.read_text().replace("greenLED", "hindJointL")
    csv.write_text(text.replace("40.0,40.0", ",").replace("80.0,80.0", ","))
    text = csv.read_text().replace("img2.png,,,,,,", "img2.png,,,50.0,40.0,,")
    csv.write_text(text)
    words = ["adapt", shared.folder, projects / "one", "--animal", "ratA", "--out"]
    run_command(monkeypatch, *words, tmp_path / "m-2")
    said = capsys.readouterr().out
    assert "from 2 frames" in said and "finder learned 1 of them" in said
    assert "left out, as they may mark another spot: hindJointL (1)" in said
    assert "--new-hips" in said and "compare the clips" in said
    assert taught["finder"]

    run_command(monkeypatch, *words, tmp_path / "m-3", "--new-hips", "--keep-finder")
    said = capsys.readouterr().out
    assert "left out" not in said and "finder" not in said
    assert "hindJointL" in taught["pose points"]
