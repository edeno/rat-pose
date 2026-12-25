"""SLEAP's predictions as the table our scoring reads."""

import numpy as np
import pandas as pd
import sleap_io as sio

from rat_pose.predict import BOX_COLUMNS


def to_table(
    predictions: sio.Labels, images: pd.DataFrame, model_id: str
) -> pd.DataFrame:
    """One row for each image and point, from the first rat SLEAP predicted.

    An image with no prediction, and a point SLEAP left out, get NaN and confidence 0.
    There is no box: the columns are kept empty so that the table reads like
    DeepLabCut's.
    """
    names = predictions.skeleton.node_names
    row = {path: i for i, path in enumerate(images.path)}
    pose = np.full((len(images), len(names), 3), np.nan)
    for frame in predictions:
        found = [r for r in frame.instances if isinstance(r, sio.PredictedInstance)]
        if found:
            points = found[0].numpy(scores=True)  # (n_names, 3): x, y, score
            pose[row[frame.video.filename[frame.frame_idx]]] = points
    table = pd.DataFrame(pose.reshape(-1, 3), columns=["x", "y", "confidence"])
    table.loc[table.x.isna(), "confidence"] = np.nan
    table["confidence"] = table.confidence.fillna(0.0)
    table[BOX_COLUMNS] = np.nan
    table["image_id"] = np.repeat(images.image_id.to_numpy(), len(names))
    # as objects, or every row gets its own copy of the name
    table["keypoint"] = np.tile(np.array(names, object), len(images))
    table["model_id"] = model_id
    return table
