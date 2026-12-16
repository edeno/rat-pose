"""Load drafted labels into Keypoint Draft for a person to check, and read them back.

Runs in Keypoint Draft's environment, not this project's; see docs/checking-labels.md.

    check_labels.py load FOLDER DRAFT.json
    check_labels.py read FOLDER CHECKED.json

FOLDER holds one PNG per frame. Both JSON files use the layout ``parse_draft`` reads;
CHECKED.json holds only the frames that were accepted.
"""

import argparse
import json
import re
from itertools import pairwise
from pathlib import Path

from keypoint_draft.project import Project

GUIDE = Path(__file__).parents[1] / "docs" / "labelling-guide.md"
SPINE = ["nose", "hoodBase", "tailBase", "tailMid", "tailTip"]


def definitions(guide: str) -> dict[str, str]:
    """Where each point goes, from the tables in the labelling guide."""
    found = {}
    for line in guide.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| `") and len(cells) == 3:
            found.update(dict.fromkeys(re.findall(r"`(\w+)`", cells[0]), cells[2]))
    return found


def load(folder: Path, draft: Path) -> None:
    """Store drafted points as a model's draft, so corrections stay separate."""
    frames = json.loads(draft.read_text())["frames"]
    names = list(dict.fromkeys(name for labels in frames.values() for name in labels))
    where = definitions(GUIDE.read_text())
    edges = [[a, b] for a, b in pairwise(SPINE) if a in names and b in names]
    project = Project(folder)
    state = project.state()
    if any(frame["annotated"] for frame in state["frames"]):
        raise SystemExit(f"{folder} already has labels; not replacing them")
    if {frame["name"] for frame in state["frames"]} != {
        f"{name}.png" for name in frames
    }:
        raise SystemExit("the images and the drafted frames differ")
    size = {f["name"]: project.frame(f["id"]) for f in state["frames"]}
    for name, labels in frames.items():
        view = size[f"{name}.png"]
        for keypoint, label in labels.items():
            if label["state"] == "placed" and not (
                0 <= label["x"] <= view["width"] - 1
                and 0 <= label["y"] <= view["height"] - 1
            ):
                raise SystemExit(f"{name}: {keypoint} is outside the image")
    project.configure(
        {
            "target": "rat",
            "prompt": "Use the rat's own left and right.",
            "provider": "anthropic",
            "model": "claude-sonnet-5-5",  # required, but never called
            "keypoints": [{"name": n, "definition": where.get(n, "")} for n in names],
            "edges": edges,
            "report_confidence": True,
        }
    )
    config = project.state()["config"]
    for frame in project.state()["frames"]:
        view = project.frame(frame["id"])
        points = {}
        for name, label in frames[Path(frame["name"]).stem].items():
            placed = label["state"] == "placed"
            points[name] = {
                "x": label["x"] if placed else None,
                "y": label["y"] if placed else None,
                "visibility": "visible" if placed else "invisible",
                "valid": True,
            }
            if placed:
                points[name]["confidence"] = label["confidence"]
        record = {
            "image": frame["name"],
            "width": view["width"],
            "height": view["height"],
            "instances": [{"id": "animal_1", "keypoints": points}],
        }
        project.submit(frame["id"], record, config)
    print(f"loaded {len(frames)} frames with {len(names)} points each")


def read(folder: Path, checked: Path) -> None:
    """Write the points of every accepted frame."""
    project = Project(folder)
    frames = {}
    views = [project.frame(frame["id"]) for frame in project.state()["frames"]]
    for view in views:
        if not view["reviewed"]:
            continue
        labels = {}
        for keypoint, point in view["points"].items():
            if point["x"] is not None:
                labels[keypoint] = {"state": "placed", "x": point["x"], "y": point["y"]}
            elif point["visibility"] == "invisible":
                labels[keypoint] = {"state": "hidden"}
            else:
                continue
            labels[keypoint]["confidence"] = 1.0
        frames[Path(view["name"]).stem] = labels
    checked.write_text(json.dumps({"frames": frames}, indent=1))
    print(f"read {len(frames)} accepted frames of {len(views)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["load", "read"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("labels", type=Path)
    options = parser.parse_args()
    {"load": load, "read": read}[options.action](options.folder, options.labels)
