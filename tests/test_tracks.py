from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rat_pose.keypoints import KEYPOINTS
from rat_pose.tracks import (
    body_length,
    clean,
    drop_short_excursions,
    fill_gaps,
    stretches,
    tail_middle,
    to_dlc,
)

NAN = np.nan


def line(n, step=1.0):
    return np.c_[np.arange(n) * step, np.zeros(n)]


def video(n=400):
    """A rat running right: LEDs 10 px apart, tail base 100 px behind their middle."""
    points = {"greenLED": (0, 5), "redLED_C": (0, -5), "tailBase": (-100, 0)}
    tables = [
        pd.DataFrame(
            {
                "image_id": np.arange(n),
                "keypoint": k,
                "x": 200.0 + dx + np.arange(n),
                "y": 300.0 + dy,
                "confidence": 0.9,
            }
        )
        for k, (dx, dy) in points.items()
    ]
    return pd.concat(tables, ignore_index=True)


def change(table, keypoint, frames, **values):
    rows = (table.keypoint == keypoint) & table.image_id.isin(frames)
    table.loc[rows, list(values)] = list(values.values())


def test_stretches():
    assert stretches(np.array([1, 1, 0, 0, 1], bool)).tolist() == [[0, 1], [4, 4]]
    assert stretches(np.zeros(3, bool)).tolist() == []


def test_only_short_pieces_next_to_a_jump_are_dropped():
    xy = line(60)
    xy[20:23] += 500  # away and back
    xy[40:] += 500  # moves for good
    out = drop_short_excursions(xy, jump=50, longest=15)
    assert np.flatnonzero(np.isnan(out[:, 0])).tolist() == [20, 21, 22]
    np.testing.assert_array_equal(out[40:], xy[40:])


def test_short_piece_between_gaps_is_kept():
    xy = line(30)
    xy[10:12] = xy[14:16] = NAN
    np.testing.assert_array_equal(drop_short_excursions(xy, 50, 15), xy)


def test_gaps_are_filled_up_to_the_limit():
    xy = line(100, step=2)
    holes = xy.copy()
    holes[10:15] = NAN  # 5 frames
    holes[40:46] = NAN  # 6 frames
    holes[:2] = holes[98:] = NAN  # nothing to join
    out = fill_gaps(holes, jump=50, longest=5)
    np.testing.assert_allclose(out[10:15], xy[10:15])
    missing = np.flatnonzero(np.isnan(out[:, 0])).tolist()
    assert missing == [0, 1, *range(40, 46), 98, 99]


def test_gap_is_not_filled_across_an_impossible_move():
    xy = line(20)
    xy[8:10] = NAN
    xy[10:] += 1000
    assert np.isnan(fill_gaps(xy, jump=50, longest=5)[8:10]).all()


def test_clean_reports_what_it_did():
    table = video()
    change(table, "tailBase", range(50, 53), x=900.0)  # brief jump
    change(table, "tailBase", range(100, 140), confidence=0.1)  # too long to fill
    change(table, "redLED_C", range(200, 205), confidence=0.6)
    change(table, "redLED_C", range(205, 210), confidence=0.2)
    tracks, doubts, summary = clean(table, (1000, 600), fps=30)
    tail = tracks[tracks.keypoint == "tailBase"].set_index("image_id")
    truth = video()
    truth = truth[truth.keypoint == "tailBase"].set_index("image_id")
    np.testing.assert_allclose(tail.x[50:53], truth.x[50:53])
    assert tail.x[100:140].isna().all() and (tail.confidence[100:140] == 0).all()
    red = tracks[tracks.keypoint == "redLED_C"].set_index("image_id")
    assert (red.confidence[205:210] == 0.6).all()  # the lower of both ends
    assert list(doubts.itertuples(index=False, name=None)) == [
        ("redLED_C", 205, 209, "filled"),
        ("tailBase", 50, 52, "filled"),
        ("tailBase", 100, 139, "missing"),
    ]
    row = summary.set_index("keypoint").loc["tailBase"]
    assert row.found == pytest.approx(357 / 400)
    assert row.filled == pytest.approx(3 / 400) and row.missing == 0.1


def test_leds_too_far_apart_are_reported():
    table = video()
    change(table, "greenLED", range(60, 100), y=335.0)
    change(table, "greenLED", range(60, 100), confidence=0.8)
    doubts = clean(table, (1000, 600), fps=30)[1]
    assert ("LEDs", 60, 99, "LEDs apart") not in set(
        doubts.itertuples(index=False, name=None)
    )  # 10% of the video: then this is their usual distance
    table = video(2000)
    change(table, "greenLED", range(60, 100), y=335.0)
    doubts = clean(table, (1000, 600), fps=30)[1]
    assert ("LEDs", 60, 99, "LEDs apart") in set(
        doubts.itertuples(index=False, name=None)
    )


def test_missing_frames_are_refused():
    table = video()
    with pytest.raises(ValueError, match="every frame"):
        clean(table[table.image_id != 7], (1000, 600), fps=30)


def test_body_length_needs_enough_frames():
    wide = video().pivot(index="image_id", columns="keypoint", values=["x", "y"])
    wide = wide.reindex(columns=pd.MultiIndex.from_product([["x", "y"], KEYPOINTS]))
    assert body_length(wide["x"], wide["y"], (1000, 600)) == pytest.approx(100)
    few = wide[:50]
    assert body_length(few["x"], few["y"], (1000, 600)) == pytest.approx(130)


def test_dlc_layout(tmp_path):
    pytest.importorskip("tables")
    table = video(5)
    wide = to_dlc(table, "model-1")
    wide.to_hdf(tmp_path / "a.h5", key="df_with_missing", format="table", mode="w")
    read = pd.read_hdf(tmp_path / "a.h5")
    assert read.columns.names == ["scorer", "bodyparts", "coords"]
    assert read["model-1", "redLED_C", "x"].tolist() == [200, 201, 202, 203, 204]
    assert read["model-1", "redLED_C", "likelihood"].tolist() == [0.9] * 5
    assert read["model-1", "nose", "x"].isna().all() and len(read) == 5


def test_saved_points_have_names_that_spyglass_knows():
    """All but the hips, for which its list has no name."""
    file = Path(__file__).with_name("spyglass_bodyparts.txt")
    known = {k for k in file.read_text().splitlines() if not k.startswith("#")}
    saved = set(to_dlc(video(5), "model-1").columns.get_level_values("bodyparts"))
    assert saved - known == {"hindJointL", "hindJointR"}


@pytest.mark.parametrize("bend", [0.3, 1.5, 3.0, -2.0])
@pytest.mark.parametrize("seen", [0.2, 0.5, 0.8])
def test_tail_middle_from_any_point_on_the_tail(bend, seen):
    def on_arc(share):
        angle = bend * share
        return np.array([[40 + 50 * np.sin(angle), 7 + 50 * np.cos(angle)]])

    middle = tail_middle(on_arc(0), on_arc(seen), on_arc(1))
    np.testing.assert_allclose(middle, on_arc(0.5), atol=1e-6)


def test_straight_tail_and_useless_point():
    base, tip = np.zeros((4, 2)), np.tile([100.0, 0.0], (4, 1))
    on_tail = np.array([[30.0, 0.0], [NAN, NAN], [-20.0, 5.0], [130.0, 5.0]])
    np.testing.assert_allclose(tail_middle(base, on_tail, tip), [[50, 0]] * 4)


def test_tail_middle_is_left_out_where_the_three_points_contradict():
    table = video()
    base = table[table.keypoint == "tailBase"]
    tip = base.assign(keypoint="tailTip", x=base.x - 80)
    mid = base.assign(keypoint="tailMid", x=base.x + 15, y=base.y + 20)  # on the body
    tracks = clean(pd.concat([table, mid, tip], ignore_index=True), (1000, 600), 30)[0]
    middle = tracks[tracks.keypoint == "tailMid"]
    assert middle.x.isna().all() and (middle.confidence == 0).all()


def test_tail_middle_is_replaced_only_between_sure_ends():
    table = video()
    base = table[table.keypoint == "tailBase"]
    mid = base.assign(keypoint="tailMid", x=base.x - 20)  # slid towards the base
    tip = base.assign(keypoint="tailTip", x=base.x - 80)
    table = pd.concat([table, mid, tip], ignore_index=True)
    change(table, "tailTip", range(100, 200), confidence=0.1)
    x = clean(table, (1000, 600), fps=30)[0].pivot(
        index="image_id", columns="keypoint", values="x"
    )
    behind = (x.tailBase - x.tailMid).to_numpy()
    assert np.allclose(behind[:100], 40) and np.allclose(behind[200:], 40)
    assert np.allclose(behind[100:200], 20)


def test_curled_tail_keeps_the_point_on_the_tail():
    angles = 4.5 * np.array([0, 0.45, 1])  # more than a half circle
    base, on_tail, tip = (np.array([[50 * np.sin(a), 50 * np.cos(a)]]) for a in angles)
    np.testing.assert_allclose(tail_middle(base, on_tail, tip), on_tail)


def test_unsure_point_on_the_tail_gives_a_straight_middle_that_is_kept():
    table = video()
    base = table[table.keypoint == "tailBase"]
    mid = base.assign(keypoint="tailMid", x=base.x - 40, y=base.y + 30, confidence=0.2)
    tip = base.assign(keypoint="tailTip", x=base.x - 80)
    tracks = clean(
        pd.concat([table, mid, tip], ignore_index=True), (1000, 600), fps=30
    )[0]
    middle = tracks[tracks.keypoint == "tailMid"]
    assert np.allclose(middle.y, 300) and (middle.confidence == 0.9).all()


def test_jumps_are_judged_in_body_lengths_and_reported():
    table = video()
    change(table, "tailBase", range(50, 53), y=400.0)  # one body length, then back
    tail = table.keypoint == "tailBase"
    table.loc[tail & (table.image_id >= 300), "y"] = 400.0  # moves one length for good
    tracks, doubts, summary = clean(table, (1000, 600), fps=30)
    y = tracks[tracks.keypoint == "tailBase"].y.to_numpy()
    assert np.allclose(y[50:53], 300)  # dropped and filled
    assert ("tailBase", 300, 300, "jump") in set(
        doubts.itertuples(index=False, name=None)
    )
    assert summary.set_index("keypoint").jumps["tailBase"] == 1


@pytest.mark.parametrize(("fps", "filled"), [(30, True), (10, False)])
def test_gaps_are_judged_in_seconds(fps, filled):
    table = video()
    change(table, "greenLED", range(50, 58), confidence=0.1)
    tracks = clean(table, (1000, 600), fps=fps)[0]
    gap = (tracks.keypoint == "greenLED") & tracks.image_id.between(50, 57)
    assert tracks.x[gap].notna().all() == filled
