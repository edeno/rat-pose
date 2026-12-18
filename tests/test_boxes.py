"""Choosing one box per frame over a whole video."""

import itertools

import numpy as np
import pytest

from rat_pose import boxes as module
from rat_pose.boxes import choose_boxes, fill_boxes, rat_odds

SIZE = 100


def at(*centres):
    """Boxes of one size around these centres."""
    return np.array([(x - 50, y - 50, SIZE, SIZE) for x, y in centres], float).reshape(
        -1, 4
    )


def test_short_jump_to_a_better_scoring_thing_is_not_followed():
    walk = [(10 * t, 0) for t in range(20)]
    boxes = [at(p, (900, 900)) for p in walk]
    scores = [np.array([0.9, 0.1]) for _ in walk]
    for t in (8, 9):
        scores[t] = np.array([0.3, 0.8])
    assert (choose_boxes(boxes, scores) == 0).all()


def test_missing_rat_is_not_replaced_by_a_weak_thing():
    boxes = [at((0, 0))] * 5 + [at((900, 900))] * 2 + [at((10, 0))] * 5
    scores = [np.array([0.95])] * 5 + [np.array([0.2])] * 2 + [np.array([0.95])] * 5
    chosen = choose_boxes(boxes, scores)
    assert chosen.tolist() == [0] * 5 + [-1] * 2 + [0] * 5


def test_rat_that_is_carried_elsewhere_is_found_again():
    boxes = [at((0, 0), (900, 900))] * 30
    scores = [np.array([0.9, 0.06])] * 10 + [np.array([0.06, 0.9])] * 20
    assert choose_boxes(boxes, scores).tolist() == [0] * 10 + [1] * 20


def test_equipment_that_never_moves_is_left_for_the_rat():
    """It can win while the rat is hidden, and the path must come back."""
    rat = [(300 + 5 * t, 0) for t in range(200)]
    boxes = [at(p, (0, 900)) for p in rat]
    scores = [np.array([0.9, 0.4])] * 200
    for t in range(80, 90):
        boxes[t], scores[t] = at((0, 900)), np.array([0.7])
    chosen = choose_boxes(boxes, scores)
    assert (np.delete(chosen, range(80, 90)) == 0).all()


def test_sleeping_rat_is_not_taken_for_equipment():
    boxes = [at((0, 0))] * 100 + [at((0, 0), (900, 900))] * 5
    scores = [np.array([0.3])] * 100 + [np.array([0.3, 0.5])] * 5
    assert (choose_boxes(boxes, scores) == 0).all()


def test_odds_count_losses_to_boxes_elsewhere():
    frames = np.array([0, 0, 1, 1, 2])
    centres = np.array([(0, 0), (900, 0), (0, 0), (30, 0), (900, 0)], float)
    odds = rat_odds(frames, centres, np.array([0.9, 0.2, 0.8, 0.5, 0.6]), size=100)
    np.testing.assert_allclose(odds, [4 / 5, 2 / 4, 4 / 5, 4 / 5, 2 / 4])


def test_frames_without_boxes():
    nothing = np.empty((0, 4)), np.empty(0)
    assert choose_boxes([nothing[0]] * 3, [nothing[1]] * 3).tolist() == [-1] * 3
    assert choose_boxes([], []).tolist() == []
    boxes = [nothing[0], at((0, 0)), nothing[0], at((5, 0))]
    scores = [nothing[1], np.array([0.9]), nothing[1], np.array([0.9])]
    assert choose_boxes(boxes, scores).tolist() == [-1, 0, -1, 0]


def path_cost(path, boxes, scores):
    """The cost the docstring describes, for one whole path."""
    frames = np.repeat(np.arange(len(boxes)), [len(b) for b in boxes])
    every = np.concatenate(boxes)
    size = np.median(every[:, 2:].max(axis=1))
    middles = every[:, :2] + every[:, 2:] / 2
    odds = rat_odds(frames, middles, np.concatenate(scores), size)
    odds = [odds[frames == t] for t in range(len(boxes))]
    total, place = 0.0, None
    for choice, b, s, o in zip(path, boxes, scores, odds, strict=True):
        if choice < 0:
            total += module.NO_BOX_COST
            continue
        here = b[choice, :2] + b[choice, 2:] / 2
        total -= np.log(s[choice] * o[choice])
        if place is not None:
            move = module.STEP_COST * np.linalg.norm(here - place) / size
            total += min(move, module.MAX_MOVE_COST)
        place = here
    return total


@pytest.mark.parametrize("seed", range(20))
def test_no_other_path_is_cheaper(seed):
    rng = np.random.default_rng(seed)
    boxes = [
        np.c_[rng.uniform(0, 600, (n, 2)), rng.uniform(40, 300, (n, 2))]
        for n in rng.integers(0, 3, 6)
    ]
    scores = [rng.uniform(0.001, 1, len(b)) for b in boxes]
    if not any(len(b) for b in boxes):
        return
    options = itertools.product(*[range(-1, len(b)) for b in boxes])
    least = min(path_cost(path, boxes, scores) for path in options)
    found = path_cost(choose_boxes(boxes, scores), boxes, scores)
    assert found == pytest.approx(least)


def test_gaps_are_filled_only_where_the_rat_stayed_near_and_came_back_soon():
    boxes = np.full((420, 4), np.nan)
    boxes[[0, 4, 6]] = at((0, 0), (40, 0), (900, 0))  # near, then far
    boxes[[7, 200]] = at((900, 0), (900, 0))  # too long
    filled = fill_boxes(boxes)
    assert np.flatnonzero(np.isfinite(filled[:, 0])).tolist() == [
        0,
        1,
        2,
        3,
        4,
        6,
        7,
        200,
    ]
    np.testing.assert_allclose(filled[2], at((20, 0))[0])
