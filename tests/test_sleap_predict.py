import numpy as np
import pandas as pd
import sleap_io as sio

from rat_pose.sleap.predict import to_table

NAMES = ["greenLED", "redLED_C", "tailBase"]


def test_predictions_become_one_row_per_image_and_point():
    images = pd.DataFrame(
        {"image_id": ["a", "b", "c"], "path": ["/f/a.png", "/f/b.png", "/g/c.png"]}
    )
    skeleton = sio.Skeleton(list(NAMES))
    first, second = sio.Video(["/f/a.png", "/f/b.png"]), sio.Video(["/g/c.png"])
    found = sio.PredictedInstance.from_numpy(
        np.array([[1.0, 2.0], [np.nan, np.nan], [5.0, 6.0]]),
        skeleton=skeleton,
        point_scores=np.array([0.9, 0.0, 0.4]),
    )
    labelled = sio.Instance.from_numpy(np.zeros((3, 2)), skeleton=skeleton)
    predictions = sio.Labels(
        [
            sio.LabeledFrame(second, 0, [labelled, found]),
            sio.LabeledFrame(first, 1, []),  # nothing found in b; a has no frame
        ],
        videos=[first, second],
        skeletons=[skeleton],
    )

    table = to_table(predictions, images, "model-1")

    assert table.image_id.tolist() == ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    assert table.keypoint.tolist() == NAMES * 3
    assert (table.model_id == "model-1").all()
    c = table[table.image_id == "c"]
    np.testing.assert_equal(c.x.to_numpy(), [1.0, np.nan, 5.0])
    np.testing.assert_equal(c.y.to_numpy(), [2.0, np.nan, 6.0])
    np.testing.assert_equal(c.confidence.to_numpy(), [0.9, 0.0, 0.4])
    rest = table[table.image_id != "c"]
    assert rest.x.isna().all() and (rest.confidence == 0).all()
    assert table.box_score.isna().all()
