"""Comparing a rebuilt dataset with the one our results come from."""

import importlib.util
from pathlib import Path

import pandas as pd

_FILE = Path(__file__).parents[1] / "scripts" / "check_dataset.py"
_SPEC = importlib.util.spec_from_file_location("check_dataset", _FILE)
check_dataset = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check_dataset)


def tables(ids, x):
    images = pd.DataFrame({"image_id": ids, "animal": "a", "video": "v"})
    images = images.assign(environment="maze", split="train")
    points = pd.DataFrame({"image_id": ids, "keypoint": "nose", "x": x, "y": 1.0})
    return images, points.assign(state="placed")


def test_changes_since_the_list_was_made_are_counted():
    then = check_dataset.list_images(*tables(["a", "b", "c"], [1.0, 2.0, 3.0]))
    now = check_dataset.list_images(*tables(["d", "b", "a"], [9.0, 2.5, 1.0]))
    now.loc[now.image_id == "a", "split"] = "val"
    assert check_dataset.compare(now, then) == {
        "same image and labels": 1,
        "labels changed": 1,
        "split changed": 1,
        "only in this build": 1,
        "missing from this build": 1,
    }


def test_the_order_of_the_labels_does_not_matter():
    images, points = tables(["a", "a"], [1.0, 2.0])
    points["keypoint"] = ["nose", "tailBase"]
    images = images.drop_duplicates("image_id")
    one = check_dataset.list_images(images, points)
    other = check_dataset.list_images(images, points[::-1])
    assert one.equals(other)
