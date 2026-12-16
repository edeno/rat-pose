import numpy as np

from rat_pose.predict import to_table


def test_every_image_gets_every_keypoint():
    found = {
        "bodyparts": np.array([[[10, 20, 0.9], [-1, -1, -1]]]),
        "bboxes": np.array([[1, 2, 30, 40]]),
        "bbox_scores": np.array([0.8]),
    }
    nothing = {
        # DeepLabCut pads with -1 when it finds no animal
        "bodyparts": np.full((1, 2, 3), -1.0),
        "bboxes": np.full((1, 4), -1.0),
        "bbox_scores": np.array([-1.0]),
    }
    output = {"a.png": found, "b.png": nothing}
    table = to_table(output, {"a.png": "a", "b.png": "b"}, ["nose", "earL"], "m")
    assert table.image_id.tolist() == ["a", "a", "b", "b"]
    assert table.confidence.tolist() == [0.9, 0, 0, 0]
    assert table.loc[0, ["x", "y", "box_x", "box_h", "box_score"]].tolist() == [
        *(10, 20, 1, 40, 0.8)
    ]
    assert table.box_x.isna().tolist() == [False, False, True, True]
    assert table.x.isna().tolist() == [False, True, True, True]
