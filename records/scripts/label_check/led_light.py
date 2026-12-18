"""Is there light of the LED's colour where the models see a blank LED?

usage: led_light.py ROOT RANKED.csv OUT.csv

Compares the colour at the models' place with that of the labelled LEDs of the same rat
and rig: ``light`` is the share of those that are dimmer. ``pair`` tells whether another
red LED of the same holder is labelled in that frame.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rat_pose.build import read_dataset

NEAR = 0.06  # body lengths around the point


def colour(image: np.ndarray, x: float, y: float, reach: float, green: bool) -> float:
    """Strongest colour of the LED near a point; white counts when it is bright."""
    reach = max(2, round(reach))
    top, left = max(0, int(y) - reach), max(0, int(x) - reach)
    part = image[top : int(y) + reach + 1, left : int(x) + reach + 1].astype(float)
    if not part.size:
        return np.nan
    blue, middle, red = part[..., 0], part[..., 1], part[..., 2]
    value = np.minimum(middle, blue) - 0.7 * red if green else red - 0.7 * blue
    return float(np.percentile(value, 90))


root = Path(sys.argv[1])
images, points, _ = read_dataset(root / "data-next")
ranked = pd.read_csv(sys.argv[2])
blank = ranked[ranked.kind == "blank"].copy()
about = images.set_index("image_id")[["path", "animal", "environment"]]
blank = blank.join(about, on="image_id")
known = ranked[(ranked.kind == "placed") & (ranked.error < 0.1)].join(
    about, on="image_id"
)
keys = ["keypoint", "animal", "environment"]
known = known.merge(blank[keys].drop_duplicates(), on=keys)
known = known.groupby(keys, group_keys=False, dropna=False).sample(
    40, replace=True, random_state=0
)
known = known.drop_duplicates(["image_id", "keypoint"])
for table in (known, blank):
    values = []
    for row in table.itertuples():
        image = cv2.imread(row.path)
        green = row.keypoint == "greenLED"
        values.append(colour(image, row.x, row.y, NEAR * row.length, green))
    table["colour"] = values
usual = {
    key: np.sort(group.colour.dropna())
    for key, group in known.groupby(keys, dropna=False)
}
blank["light"] = [
    np.searchsorted(u, r.colour) / len(u)
    if (u := usual.get((r.keypoint, r.animal, r.environment))) is not None
    else np.nan
    for r in blank.itertuples()
]
red = points[(points.state == "placed") & points.keypoint.str.startswith("redLED")]
count = red.groupby("image_id").size()
blank["pair"] = blank.keypoint.str.startswith("redLED") & (
    blank.image_id.map(count).fillna(0) > 0
)
blank.drop(columns="path").to_csv(sys.argv[3], index=False)
