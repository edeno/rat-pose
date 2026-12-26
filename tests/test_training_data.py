import numpy as np
import pandas as pd
import pytest

from rat_pose.training_data import (
    add_labels,
    balance,
    balance_rigs,
    finder_images,
    hide_led_blanks,
    replay_points,
    select_training,
    standard_points,
    until_redefined,
)

NONE = pd.DataFrame({"image_id": [], "keypoint": []})  # no disputed points


def table(**columns):
    return pd.DataFrame(columns)


def test_only_training_images_are_selected():
    splits = ["train", "val", "test_new_rig", "test_new_animal", "excluded"]
    images = table(image_id=list("abcde"), split=splits)
    assert list(select_training(images).image_id) == ["a"]
    assert list(select_training(images, every_split=True).image_id) == list("abcd")


def test_a_rig_can_be_left_out_of_training_to_test_it_as_a_new_one():
    images = table(
        image_id=list("abcd"),
        split=["train", "train", "test_new_rig", "val"],
        environment=["maze", None, "maze", "box"],
    )
    kept = select_training(images, every_split=True, without_rigs=["maze"])
    assert list(kept.image_id) == ["b", "d"]
    with pytest.raises(ValueError, match="no images of"):
        select_training(images, without_rigs=["mazes"])


def coco_of(animals):
    """One annotated image per entry of ``animals``."""
    ids = range(1, len(animals) + 1)
    return {
        "images": [{"id": i, "file_name": f"{i}.png"} for i in ids],
        "annotations": [{"id": i, "image_id": i, "bbox": [0, 0, i, i]} for i in ids],
        "categories": [],
    }


def test_rare_animals_are_repeated_at_most_three_times():
    animals = ["rare"] + ["some"] * 4 + ["many"] * 9 + ["common"] * 9
    by_file = {f"{i}.png": a for i, a in enumerate(animals, start=1)}
    coco = balance(coco_of(animals), by_file)
    entries = pd.Series([by_file[i["file_name"]] for i in coco["images"]])
    # the median animal has 6.5 images
    assert entries.value_counts().to_dict() == {
        "rare": 3,
        "some": 8,
        "many": 9,
        "common": 9,
    }
    ids = [i["id"] for i in coco["images"]]
    assert len(set(ids)) == len(ids)
    files = {i["id"]: i["file_name"] for i in coco["images"]}
    for a in coco["annotations"]:
        assert files[a["image_id"]] == f"{a['bbox'][2]}.png"


def test_rats_with_many_images_lose_none():
    animals = ["many"] * 30 + ["few"] * 4 + ["fewer"] * 4
    by_file = {f"{i}.png": a for i, a in enumerate(animals, start=1)}
    coco = balance(coco_of(animals), by_file)
    entries = [by_file[i["file_name"]] for i in coco["images"]]
    assert entries.count("many") == 30


def test_rigs_with_a_small_share_are_shown_more_often():
    rigs = ["a"] * 60 + ["b"] * 30 + ["c"] * 10 + ["d"] * 2 + [None] * 3
    coco = coco_of(["r"] * len(rigs))
    shown = balance_rigs(coco, {f"{i}.png": rig for i, rig in enumerate(rigs, 1)})
    names = [int(image["file_name"].removesuffix(".png")) for image in shown["images"]]
    count = pd.Series([rigs[n - 1] or "none" for n in names]).value_counts()
    # an equal share is 25.5 of 102 frames; "d" would need 13 times and gets four, and
    # frames whose rig is not known stay as they are
    assert count.to_dict() == {"a": 60, "b": 30, "c": 30, "d": 8, "none": 3}
    assert set(names) == set(range(1, len(rigs) + 1))


def test_our_own_frames_can_be_shown_more_often():
    animals = ["rare"] + ["common"] * 9 + ["many"] * 9
    by_file = {f"{i}.png": a for i, a in enumerate(animals, start=1)}
    coco = balance(coco_of(animals), by_file, {"1.png": 4, "2.png": 5})
    entries = pd.Series([i["file_name"] for i in coco["images"]]).value_counts()
    # the rare rat is already shown three times
    assert entries["1.png"] == 12
    assert entries["2.png"] == 5
    assert entries["3.png"] == 1


def test_the_rat_finder_learns_only_from_boxes_around_one_whole_rat():
    images = table(image_id=list("abc"), video=["v", "v", "20211128_ch65_1"])
    points = table(
        image_id=list("aabbc"),
        keypoint=["nose", "tailBase", "nose", "tailBase", "tailBase"],
        state=["placed", "placed", "placed", "hidden", "placed"],
    )
    assert finder_images(images, points).image_id.tolist() == ["a"]


def test_the_rat_finder_does_not_learn_boxes_that_stop_at_the_shoulders():
    images = table(image_id=list("ab"), video="v")
    points = table(
        image_id=list("aaabbb"),
        keypoint=["greenLED", "forelimbL", "spine1"] + ["greenLED", "spine1", "spine4"],
        state="placed",
    )
    assert finder_images(images, points).image_id.tolist() == ["b"]


def test_finder_learns_from_the_head_alone_only_where_the_body_is_never_seen():
    images = pd.DataFrame(
        {
            "image_id": ["dark", "dark_no_light", "lit"],
            "video": ["v1", "v1", "v2"],
            "environment": ["dark-maze", "dark-maze", "lit-maze"],
        }
    )
    points = pd.DataFrame(
        {
            "image_id": ["dark", "dark_no_light", "lit"],
            "keypoint": ["greenLED"] * 3,
            "state": ["placed", "hidden", "placed"],
        }
    )
    assert finder_images(images, points).empty
    taught = finder_images(images, points, head_rigs=["dark-maze"])
    assert taught.image_id.tolist() == ["dark"]
    with pytest.raises(ValueError, match="unlit-maze"):
        finder_images(images, points, head_rigs=["unlit-maze"])


def test_a_blank_beside_another_red_led_is_not_taught_as_absent():
    """People often label one of the red LEDs of a holder and leave the others."""
    images = table(image_id=list("abcd"), video="v")
    points = table(
        image_id=list("abcabc"), keypoint=["redLED_C"] * 3 + ["greenLED"] * 3
    )
    other = table(image_id=["d"], keypoint=["redLED_L"])
    points = pd.concat([points, other]).assign(x=1.0, y=1.0, state="placed")
    result = hide_led_blanks(images, points, NONE)
    hidden = result[result.state == "hidden"]
    assert hidden[["image_id", "keypoint"]].to_numpy().tolist() == [["d", "greenLED"]]


def test_disputed_leds_are_not_taught_as_absent():
    """Two people placed it, in different spots, so it can be seen."""
    images = table(image_id=list("abcd"), video="v")
    points = table(image_id=list("abc"), keypoint="redLED_C", x=1.0, y=1.0)
    points = points.assign(state="placed")
    assert (hide_led_blanks(images, points, NONE).state == "hidden").sum() == 1
    disputed = table(image_id=["d", "d"], keypoint=["redLED_C", "redLED_C"])
    assert (hide_led_blanks(images, points, disputed).state == "placed").all()


@pytest.mark.parametrize(("labelled", "hidden"), [(2, 0), (4, 6)])
def test_blanks_count_only_if_three_in_ten_frames_have_the_label(labelled, hidden):
    images = table(image_id=list("abcdefghij"), video="v")
    points = table(image_id=list("abcdefghij")[:labelled], keypoint="redLED_C")
    result = hide_led_blanks(images, points.assign(x=1.0, y=1.0, state="placed"), NONE)
    assert (result.state == "hidden").sum() == hidden


def test_led_blanks_are_hidden_only_where_that_led_is_usually_labelled():
    images = table(image_id=list("abcdefgh"), video=["v"] * 5 + ["w"] * 3)
    rows = [(i, "redLED_C") for i in "abcd"] + [(i, "greenLED") for i in "abcdefgh"]
    rows = [r for r in rows if r != ("e", "greenLED")] + [("e", "tailBase")]
    points = table(
        image_id=[r[0] for r in rows],
        keypoint=[r[1] for r in rows],
        x=1.0,
        y=1.0,
        state="placed",
    )
    result = hide_led_blanks(images, points, NONE)
    hidden = result[result.state == "hidden"]
    # both LEDs in e; nothing in w, whose red LED nobody labelled
    assert set(zip(hidden.image_id, hidden.keypoint, strict=True)) == {
        ("e", "redLED_C"),
        ("e", "greenLED"),
    }
    assert hidden[["x", "y"]].isna().all(axis=None)
    assert len(result) == len(points) + 2


@pytest.mark.usefixtures("dlc")
def test_replay_fills_only_sure_body_points_that_have_no_label():
    points = table(
        image_id=["i", "i"], keypoint=["tailBase", "nose"], state=["placed", "hidden"]
    )
    made = table(
        image_id=["i"] * 6 + ["j"],
        keypoint=["tailBase", "nose", "earL", "earR", "redLED_L", "spine1", "earL"],
        x=[1.0, 2.0, 3.0, 4.0, 5.0, np.nan, 7.0],
        y=[1.0, 2.0, 3.0, 4.0, 5.0, np.nan, 7.0],
        confidence=[0.99, 0.9, 0.9, 0.5, 0.95, 0.0, 0.6],
    )
    filled = replay_points(points, made, sure=0.6, enough=0)
    # not the labelled tail base, the hidden nose, the unsure ear or the LED
    assert filled.to_dict("records") == [
        {"image_id": "i", "keypoint": "earL", "x": 3.0, "y": 3.0},
        {"image_id": "j", "keypoint": "earL", "x": 7.0, "y": 7.0},
    ]


def test_replay_leaves_out_points_with_too_few_labels_to_trust_the_model():
    points = table(
        image_id=["i", "j", "k", "i", "x"],
        keypoint=["earL", "earL", "earL", "nose", "nose"],
        state=["placed", "placed", "hidden", "placed", "placed"],
    )
    made = table(
        image_id=["l", "l", "i", "j", "k"],
        keypoint=["earL", "nose", "tailTip", "tailTip", "tailTip"],
        x=[1.0] * 5,
        y=[1.0] * 5,
        confidence=[0.9] * 5,
    )
    # ear: 2 placed labels; nose: 1 in the model's frames (x is not one); tail tip: 0
    assert list(replay_points(points, made, enough=2).keypoint) == ["earL"]
    assert list(replay_points(points, made, enough=1).keypoint) == ["earL", "nose"]


def test_standard_points_leaves_out_retired_names_and_other_spots():
    images = table(image_id=["i", "j"], environment=["hexmaze", "maze"])
    points = table(
        image_id=["i", "i", "i", "j", "j", "j", "j"],
        keypoint=[
            "greenLED",
            "forelimbL",
            "head",
            "forelimbL",
            "back",
            "hoodBase",
            "nose",
        ],
        state=["placed"] * 7,
    )
    kept = standard_points(images, points)
    # the hex maze's forelimb labels mark the shoulder; head, back, hoodBase are retired
    assert list(zip(kept.image_id, kept.keypoint, strict=True)) == [
        ("i", "greenLED"),
        ("j", "forelimbL"),
        ("j", "nose"),
    ]
    assert list(kept.columns) == list(points.columns)


def test_labels_of_redefined_names_are_left_for_later_ones():
    points = table(
        image_id=["i", "i", "i", "j"],
        keypoint=["greenLED", "hindJointL", "hindJointR", "spine1"],
        state=["placed", "placed", "hidden", "placed"],
    )
    kept = until_redefined(points)
    # the dataset's hip labels mark the flank, the name now means the haunch
    assert list(zip(kept.image_id, kept.keypoint, strict=True)) == [
        ("i", "greenLED"),
        ("j", "spine1"),
    ]
    assert list(kept.columns) == list(points.columns)


def test_training_leaves_out_named_frames():
    images = table(image_id=list("abc"), split=["train"] * 3, environment=["maze"] * 3)
    kept = select_training(images, without_frames={"b", "z"})
    assert list(kept.image_id) == ["a", "c"]


def test_added_labels_join_the_placed_ones_of_frames_in_use():
    images = table(image_id=["i", "j"])
    points = table(
        image_id=["i", "j"],
        keypoint=["greenLED"] * 2,
        x=[1.0, 2.0],
        y=[1.0, 2.0],
        state=["placed"] * 2,
        labeler=["ann"] * 2,
    )
    extra = table(
        image_id=["i", "i", "k"],
        keypoint=["hindJointL", "nose", "hindJointL"],
        x=[5.0, None, 7.0],
        y=[6.0, None, 8.0],
        state=["placed", "hidden", "placed"],
        confidence=[0.5, 0.7, 0.5],
    )
    joined, frames = add_labels(images, points, extra)
    # a labeller's "hidden" means it would be guessing, so the point stays unlabelled;
    # frame k is not in use
    assert list(zip(joined.image_id, joined.keypoint, joined.x, strict=True)) == [
        ("i", "greenLED", 1.0),
        ("j", "greenLED", 2.0),
        ("i", "hindJointL", 5.0),
    ]
    assert list(joined.columns) == list(points.columns)
    assert joined.labeler.iloc[-1] == "claude"
    assert frames == {"i"}


def test_added_labels_may_not_replace_a_label():
    images = table(image_id=["i"])
    points = table(
        image_id=["i"], keypoint=["nose"], x=[1.0], y=[1.0], state=["placed"]
    )
    extra = table(image_id=["i"], keypoint=["nose"], x=[5.0], y=[6.0], state=["placed"])
    with pytest.raises(ValueError, match="already labelled"):
        add_labels(images, points, extra)
