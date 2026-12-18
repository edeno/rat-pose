"""Put the middle of the tail halfway along the tail, by following it from base to tip.

usage: place_tail_middle.py PICTURES LABELS.json KEY.json [HELP.json]

Changes the labels and the key in place and writes ``LABELS-tails.png``: each tail close
up, plain and with the line that was followed. Look at all of them. Where the line left the
tail, HELP.json says what to do for that frame number, in (x, y) picture pixels:

tailBase, tailTip
    Move this end.
line
    The whole tail drawn by hand, base to tip; nothing is followed.
covered
    True where something lies over the middle: it is left without a label.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import sato
from skimage.graph import route_through_array


def follow(picture, stops):
    """The line between two (x, y) points along a pale or dark ridge."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(float)
    stops = np.array(stops, float)
    margin = max(np.hypot(*(stops[-1] - stops[0])), 40) / 2 + 20
    low = np.maximum(stops.min(axis=0) - margin, 0).astype(int)
    high = np.minimum(stops.max(axis=0) + margin, np.array(grey.shape)[::-1] - 1)
    high = high.astype(int)
    part = cv2.GaussianBlur(grey, (0, 0), 1)[low[1] : high[1] + 1, low[0] : high[0] + 1]
    around = cv2.GaussianBlur(part, (0, 0), 15)
    contrast = np.sqrt(cv2.GaussianBlur((part - around) ** 2, (0, 0), 15)) + 4
    cells = np.clip(
        (stops - low)[:, ::-1].round().astype(int), 0, np.array(part.shape) - 1
    )
    best = None
    for dark in (False, True):
        ridge = sato(part, sigmas=[3, 4, 5], black_ridges=dark) / contrast
        ridge = np.clip(ridge / (np.percentile(ridge, 98) + 1e-6), 0, 1)
        path, cost = route_through_array(1 / (0.02 + ridge**2), *cells, geometric=True)
        if best is None or cost < best[0]:
            best = cost, np.array(path)[:, ::-1] + low
    line = np.pad(best[1].astype(float), ((3, 3), (0, 0)), "edge")
    return np.stack(
        [np.convolve(line[:, i], np.ones(7) / 7, "valid") for i in (0, 1)], 1
    )


def halfway(line):
    """The point halfway along a line of (x, y) points, and the length of the line."""
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    return (
        np.array([np.interp(along[-1] / 2, along, line[:, i]) for i in (0, 1)]),
        along[-1],
    )


def close_up(picture, line, middle, name, size=600):
    centre = (line.min(axis=0) + line.max(axis=0)) / 2
    zoom = size / max(np.ptp(line, axis=0).max() * 1.5, 120)
    move = np.array(
        [[zoom, 0, size / 2 - zoom * centre[0]], [0, zoom, size / 2 - zoom * centre[1]]]
    )
    plain = cv2.warpAffine(picture, move, (size, size), flags=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(plain, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(4, (3, 3)).apply(lab[..., 0])
    plain = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    for k in range(0, 1200, 50):
        for axis in (0, 1):
            at = int(zoom * k + move[axis, 2])
            if 0 < at < size:
                spot = (at, 15) if axis == 0 else (2, at)
                cv2.putText(plain, str(k), spot, 0, 0.4, (0, 255, 255), 1)
    drawn = plain.copy()
    shown = (line * zoom + move[:, 2]).astype(int)
    cv2.polylines(drawn, [shown.reshape(-1, 1, 2)], False, (255, 0, 255), 1)
    x, y = (middle * zoom + move[:, 2]).astype(int).tolist()
    cv2.circle(drawn, (x, y), 7, (0, 255, 0), 2)
    cv2.putText(drawn, name, (10, 40), 0, 0.7, (255, 255, 255), 2)
    return np.hstack([plain, drawn])


def main(pictures, labels_file, key_file, help_file=None):
    labels = json.loads(Path(labels_file).read_text())
    key = json.loads(Path(key_file).read_text())
    helped = json.loads(Path(help_file).read_text()) if help_file else {}
    views = []
    for name, points in labels["frames"].items():
        change = helped.get(name[:2], {})
        if "line" in change:
            change |= {"tailBase": change["line"][0], "tailTip": change["line"][-1]}
        for end in ("tailBase", "tailTip"):
            if end in change:
                points[end] |= dict(zip("xy", change[end], strict=True))
                key[name]["from"][end] = "claude"
        if change.get("covered"):
            points.pop("tailMid", None)
            key[name]["from"].pop("tailMid", None)
            continue
        ends = [points.get(end, {}) for end in ("tailBase", "tailTip")]
        if any(end.get("state") != "placed" for end in ends):
            continue
        picture = cv2.imread(str(Path(pictures) / f"{name}.png"))
        base, tip = ([end["x"], end["y"]] for end in ends)
        line = np.array(change.get("line") or follow(picture, [base, tip]), float)
        middle, long = halfway(line)
        old = points.get("tailMid", {})
        if old.get("state") == "placed":
            moved = np.hypot(*(middle - [old["x"], old["y"]])) / long
            print(f"{name}: moved {moved:.3f} of the tail")
        points["tailMid"] = {
            "state": "placed",
            "x": round(float(middle[0]), 1),
            "y": round(float(middle[1]), 1),
            "confidence": 0.8,
        }
        key[name]["from"]["tailMid"] = "claude"
        views.append(close_up(picture, line, middle, name))
    Path(labels_file).write_text(json.dumps(labels, indent=1))
    Path(key_file).write_text(json.dumps(key, indent=1))
    views += [np.zeros_like(views[0])] * (-len(views) % 3)
    rows = [np.hstack(views[i : i + 3]) for i in range(0, len(views), 3)]
    cv2.imwrite(str(Path(labels_file).with_suffix("")) + "-tails.png", np.vstack(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
