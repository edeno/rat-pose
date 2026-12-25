"""Choose one box per frame so that the boxes of a video follow one moving rat.

The rat finder judges every frame on its own. Where the rat is hard to see it can prefer
a thing that looks like one, and jump there and back. Over a whole video such a jump
costs more than it gains. A thing that never moves would still win, as following it
costs nothing, so places that keep losing to a better box elsewhere count against a box.
"""

from itertools import pairwise

import numpy as np

STEP_COST = 4.0  # for a move of one box size from one frame to the next
MAX_MOVE_COST = 8.0  # no move costs more, so a rat carried elsewhere is found again
NO_BOX_COST = 4.0  # a frame without a rat, about a box with score 0.02
LONGEST_GAP = 150  # frames without a box that are filled if the rat hardly moved
APART = 0.75  # box sizes between centres, from which two boxes cannot be the same rat


def rat_odds(
    frames: np.ndarray, centres: np.ndarray, scores: np.ndarray, size: float
) -> np.ndarray:
    """How often a box at this place is the best one of its frame.

    There is one rat, so when two boxes are apart at least one is something else. A
    piece of equipment loses in most frames; a sleeping rat has no rival and does not.

    Parameters
    ----------
    frames, scores : np.ndarray, shape (n_boxes,)
    centres : np.ndarray, shape (n_boxes, 2)

    Returns
    -------
    np.ndarray, shape (n_boxes,)
        In (0, 1), over all boxes within about a third of a box size.
    """
    best = np.lexsort((-scores, frames))
    best = best[np.r_[True, np.diff(frames[best]) > 0]]
    winner = best[np.searchsorted(frames[best], frames)]
    far = np.linalg.norm(centres - centres[winner], axis=1) > APART * size
    cell = ((centres - centres.min(axis=0)) / (size / 4)).astype(int) + 1
    seen, won = np.zeros((2, *(cell.max(axis=0) + 2)))
    np.add.at(seen, tuple(cell.T), 1)
    np.add.at(won, tuple(cell[~far].T), 1)
    around = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    total_won, total_seen = (
        np.sum([counts[cell[:, 0] + dx, cell[:, 1] + dy] for dx, dy in around], axis=0)
        for counts in (won, seen)
    )
    return (total_won + 1) / (total_seen + 2)


def choose_boxes(boxes: list[np.ndarray], scores: list[np.ndarray]) -> np.ndarray:
    """Find the cheapest path through the boxes of all frames.

    A box costs the negative logarithm of its score and of ``rat_odds``, and each move
    in proportion to its length in box sizes. Frames without a box keep the place the
    rat was last seen.

    Parameters
    ----------
    boxes : list of np.ndarray
        Per frame, shape (n_boxes, 4): left, top, width, height.
    scores : list of np.ndarray
        Per frame, shape (n_boxes,), in (0, 1].

    Returns
    -------
    np.ndarray
        Shape (n_frames,): which box to use, or -1 for none.
    """
    chosen = np.full(len(boxes), -1)
    if not any(len(b) for b in boxes):
        return chosen
    every, counts = np.concatenate(boxes), [len(b) for b in boxes]
    size = np.median(every[:, 2:].max(axis=1))
    middles = every[:, :2] + every[:, 2:] / 2
    score = np.concatenate(scores)
    odds = rat_odds(np.repeat(np.arange(len(boxes)), counts), middles, score, size)
    split = np.cumsum(counts)[:-1]
    costs = np.split(-np.log(np.clip(score, 1e-6, 1) * odds), split)
    # a state is the place of a box in this frame, or where the rat was last seen; it
    # starts as nowhere, from which every move is free
    places, cost, history = np.full((1, 2), np.nan), np.zeros(1), []
    for centres, own in zip(np.split(middles, split), costs, strict=True):
        far = np.linalg.norm(centres[:, None] - places[None], axis=2) / size
        move = np.nan_to_num(np.minimum(STEP_COST * far, MAX_MOVE_COST))
        best = (cost + move).argmin(axis=1)
        rows = np.arange(len(centres))
        reached = cost[best] + move[rows, best] + own
        unseen = cost + NO_BOX_COST
        # a place this much dearer than another one can never win any more
        keep = np.flatnonzero(unseen <= min([*reached, *unseen]) + MAX_MOVE_COST)
        history.append((len(centres), best, keep))
        places = np.concatenate([centres, places[keep]])
        cost = np.concatenate([reached, unseen[keep]])
    state = int(cost.argmin())
    for frame in range(len(boxes) - 1, -1, -1):
        found, best, keep = history[frame]
        if state < found:
            chosen[frame] = state
            state = int(best[state])
        else:
            state = int(keep[state - found])
    return chosen


def fill_boxes(chosen: np.ndarray) -> np.ndarray:
    """Draw boxes in short gaps between two boxes at nearly the same place.

    The finder can miss a rat that is in plain view. The pose model then still gets to
    look, and its confidence tells whether the rat is there.

    Parameters
    ----------
    chosen : np.ndarray, shape (n_frames, 4)
        Left, top, width, height; NaN without a box.

    Returns
    -------
    np.ndarray, shape (n_frames, 4)
    """
    filled = chosen.copy()
    found = np.flatnonzero(np.isfinite(chosen[:, 0]))
    for a, b in pairwise(found):
        if not 1 < b - a <= LONGEST_GAP + 1:
            continue
        first, last = chosen[a], chosen[b]
        move = np.linalg.norm(last[:2] + last[2:] / 2 - first[:2] - first[2:] / 2)
        if move <= APART * max(*first[2:], *last[2:]):
            share = np.arange(1, b - a)[:, None] / (b - a)
            filled[a + 1 : b] = first + (last - first) * share
    return filled
