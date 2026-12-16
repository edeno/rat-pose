import numpy as np
import pandas as pd
import pytest

from rat_pose.metrics import (
    bootstrap,
    match_rate_at_wrong,
    paired_difference,
    rates,
    right_animal_rate,
    score,
)

LENGTH = 100.0  # px


def make(n=10, animal="a", video=None, keypoint="greenLED", offset=0.0, confidence=0.9):
    """Images with one placed point each, and predictions ``offset`` px away."""
    ids = [f"{animal}-{i}" for i in range(n)]
    images = pd.DataFrame(
        {
            "image_id": ids,
            "animal": animal,
            "environment": "maze",
            "video": video or [f"{animal}-v{i % 2}" for i in range(n)],
            "width": 800,
            "height": 600,
        }
    )
    points = pd.DataFrame(
        {"image_id": ids, "keypoint": keypoint, "x": 300.0, "y": 200.0}
    ).assign(state="placed")
    predictions = points.drop(columns="state").assign(
        model_id="m", x=300.0 + np.broadcast_to(offset, n), confidence=confidence
    )
    boxes = {"box_x": 250.0, "box_y": 150.0, "box_w": 100.0, "box_h": 100.0}
    return images, points, predictions.assign(**boxes, box_score=1.0)


def scored(*parts):
    images, points, predictions = (
        pd.concat(tables, ignore_index=True) for tables in zip(*parts, strict=True)
    )
    lengths = {(a, "maze", 800, 600): LENGTH for a in images.animal.unique()}
    return score(predictions, points, images, lengths)


def test_rates_known_answer():
    # 6 exact, 1 between the limits, 2 wrong, 1 wrong but not confident
    offset = np.array([0, 0, 0, 0, 0, 10, 11, 26, 400, 400.0])
    confidence = np.array([0.9] * 9 + [0.1])
    row = rates(scored(make(offset=offset, confidence=confidence)), 0.5).iloc[0]
    assert row.usable == pytest.approx(0.6)
    assert row.wrong == pytest.approx(0.2)


def test_hidden_confident_is_wrong():
    images, points, predictions = make(confidence=[0.9] * 5 + [0.1] * 5)
    hidden = points.index.isin([0, 1, 5])
    points.loc[hidden, ["x", "y", "state"]] = [np.nan, np.nan, "hidden"]
    row = rates(scored((images, points, predictions)), 0.5).iloc[0]
    assert row.wrong == pytest.approx(2 / 10)
    assert row.usable == pytest.approx(3 / 7)  # of the placed points only


def test_unlabelled_ignored():
    images, points, predictions = make()
    extra = predictions.assign(keypoint="nose", x=999.0)
    table = scored((images, points, pd.concat([predictions, extra])))
    pd.testing.assert_frame_equal(table, scored((images, points, predictions)))


def test_missing_prediction_row_raises():
    images, points, predictions = make()
    with pytest.raises(ValueError, match="1 labelled point"):
        scored((images, points, predictions.iloc[1:]))


def test_failed_detection_is_neither_usable_nor_wrong():
    images, points, predictions = make()
    predictions.loc[0, ["x", "y", "confidence"]] = [np.nan, np.nan, 0.0]
    row = rates(scored((images, points, predictions)), 0.0).iloc[0]
    assert (row.usable, row.wrong) == (0.9, 0)


def test_threshold_free_comparison():
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0, 1, 400)
    offset = np.where(rng.uniform(0, 1, 400) < 0.1 * (1 - confidence), 300.0, 0.0)
    before = scored(make(400, offset=offset, confidence=confidence))
    after = before.assign(confidence=before.confidence**5 / 3)
    one, two = match_rate_at_wrong(before), match_rate_at_wrong(after)
    assert one.usable == two.usable
    assert 0 < one.usable < 1
    # the threshold found gives the same rates when used directly
    row = rates(before, one.threshold).iloc[0]
    assert (row.usable, row.wrong) == pytest.approx((one.usable, one.wrong))
    assert row.wrong <= 0.01


def test_tied_confidences_are_accepted_or_rejected_together():
    table = scored(make(100, offset=np.array([0.0] * 95 + [300.0] * 5)))
    assert match_rate_at_wrong(table).usable == 0


def test_animal_averaging():
    table = scored(make(1000, "big"), make(100, "small", offset=300.0))
    assert rates(table, 0.5).usable.mean() == 0.5
    assert match_rate_at_wrong(table, max_wrong=0.5).usable == 0.5


def test_perfect_and_shifted():
    assert match_rate_at_wrong(scored(make())).usable == 1
    assert match_rate_at_wrong(scored(make(offset=LENGTH / 2))).usable == 0


def test_right_animal():
    images, points, predictions = make()
    predictions.loc[0, "box_x"] = 600.0
    predictions.loc[1, "box_x"] = np.nan  # no box found
    assert right_animal_rate(predictions, points, images) == pytest.approx(0.8)


def test_bootstrap_interval_covers_animal_spread():
    good, bad = make(50, "a"), make(50, "b", offset=300.0)
    draws = bootstrap(scored(good, bad), 0.5, n=500)
    assert set(np.unique(draws.usable)) == {0.0, 0.5, 1.0}
    assert draws.usable.mean() == pytest.approx(0.5, abs=0.1)
    again = bootstrap(scored(good, bad), 0.5, n=500)
    pd.testing.assert_frame_equal(draws, again)


def mixed_table(seed):
    """Several animals and keypoints, uneven counts, ties and hidden points."""
    rng = np.random.default_rng(seed)
    n = 240
    animal = rng.choice(["a", "b", "c"], n, p=[0.7, 0.2, 0.1])
    keypoint = rng.choice(["greenLED", "nose", "tailBase"], n)
    keypoint[(animal == "c") & (keypoint == "nose")] = "greenLED"  # c has no nose
    placed = rng.uniform(size=n) > 0.15
    error = rng.exponential(0.1, n)
    return pd.DataFrame(
        {
            "image_id": np.arange(n).astype(str),
            "animal": animal,
            "environment": "maze",
            "video": [
                f"{a}{i}" for a, i in zip(animal, rng.integers(4, size=n), strict=True)
            ],
            "keypoint": keypoint,
            "placed": placed,
            "confidence": rng.integers(0, 25, n) / 25,
            "error": np.where(placed, error, np.nan),
            "usable": placed & (error <= 0.1),
            "wrong": ~placed | (error > 0.25),
        }
    )


def rates_by_hand(table, threshold):
    """Average over animals, then keypoints, written as plain loops."""
    usable, wrong = [], []
    for _, of_keypoint in table.groupby("keypoint"):
        u, w = [], []
        for _, rows in of_keypoint.groupby("animal"):
            yes = rows.confidence > threshold
            if rows.placed.any():
                u.append((rows.usable & yes).sum() / rows.placed.sum())
            w.append((rows.wrong & yes).sum() / len(rows))
        usable.append(np.mean(u))
        wrong.append(np.mean(w))
    return np.mean(usable), np.mean(wrong)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("max_wrong", [0.02, 0.1])
def test_operating_point_matches_brute_force(seed, max_wrong):
    table = mixed_table(seed)
    tried = [rates_by_hand(table, t) for t in np.unique(table.confidence)]
    best = max(usable for usable, wrong in tried if wrong <= max_wrong)
    point = match_rate_at_wrong(table, max_wrong)
    assert point.usable == pytest.approx(best)
    assert rates_by_hand(table, point.threshold) == pytest.approx(point[1:])


def test_bootstrap_centre_and_video_resampling():
    table = mixed_table(0)
    draws = bootstrap(table, 0.4, n=2000)
    usable, wrong = rates_by_hand(table, 0.4)
    assert draws.usable.mean() == pytest.approx(usable, abs=0.03)
    assert draws.wrong.mean() == pytest.approx(wrong, abs=0.03)
    one_animal = table[table.animal == "a"]
    assert bootstrap(one_animal, 0.4, n=50).usable.std() > 0  # from videos alone


def test_paired_difference_needs_the_same_points():
    table = mixed_table(0)
    same = paired_difference(table, 0.4, table, 0.4, n=50)
    assert (same == 0).all().all()
    with pytest.raises(ValueError, match="same points"):
        paired_difference(table, 0.4, table[table.keypoint != "nose"], 0.4, n=50)


def test_right_animal_weighs_animals_equally_and_uses_both_box_sides():
    many, few = make(90, "a"), make(10, "b")
    few[2]["box_x"] = 600.0
    images, points, predictions = (
        pd.concat(t, ignore_index=True) for t in zip(many, few, strict=True)
    )
    assert right_animal_rate(predictions, points, images) == 0.5
    images, points, predictions = make()
    predictions = predictions.assign(box_x=290.0, box_w=20.0, box_y=0.0, box_h=300.0)
    assert right_animal_rate(predictions, points, images) == 1


def test_error_uses_both_axes_and_the_length_for_this_image_size():
    images, points, predictions = make(4)
    moved = predictions.assign(x=330.0, y=240.0)
    lengths = {("a", "maze", 800, 600): 100.0, ("a", "maze", 600, 800): 10.0}
    assert score(moved, points, images, lengths).error.tolist() == [0.5] * 4


def test_only_placed_and_hidden_points_can_be_scored():
    images, points, predictions = make()
    points.loc[0, "state"] = "unclear"
    with pytest.raises(ValueError, match="unclear"):
        scored((images, points, predictions))


def test_paired_difference_is_first_minus_second():
    good, bad = scored(make(20)), scored(make(20, offset=300.0, confidence=0.3))
    draws = paired_difference(good, 0.5, bad, 0.1, n=20)
    assert (draws.usable == 1).all() and (draws.wrong == -1).all()
