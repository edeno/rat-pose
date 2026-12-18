"""What Claude decided after looking at the suspects of rank_labels.py, 2026-12-17.

usage: decisions.py FOLDER CORRECTIONS.csv

Numbers are rows of look_placed.csv and look_blank.csv. Adds to the corrections: a label
that is moved gets the models' place, one without x and y is neither taught nor scored.
"""

import sys
from pathlib import Path

import pandas as pd

# off the rat or the light, or too doubtful to teach from
REMOVE = [11, 51, 52, 53, 56, 57, 58, 105, 119, 133, 140, 143, 145, 154, 165, 166]
REMOVE += [170, 171, 172, 174, 204, 205, 221, 228, 230, 298, 300, 306, 354]
REMOVE += [472, 474, 567]
# the right place is plain in the picture, and the models are on it
MOVE = [159, 160, 218, 232, 235, 240, 241, 243, 246, 260, 263, 267, 284, 299, 307]
MOVE += [308, 312, 314, 315, 318, 357, 374, 382, 384, 385, 446, 456, 495, 496, 497]
MOVE += [498, 500, 501, 502, 503, 505, 506, 516, 518, 519, 520, 543, 547, 552, 553, 554]
MOVE += [558, 560, 563, 565, 566, 573, 574]
MID_IS_TIP = (446, 572)  # the names of the middle and the tip were swapped
# blank LEDs of which some light shows, so a blank does not mean hidden
LIT = [
    *range(0, 7),
    8,
    9,
    29,
    30,
    31,
    34,
    38,
    39,
    41,
    44,
    47,
    *range(61, 78),
    80,
    82,
    84,
]
LIT += [
    90,
    94,
    95,
    103,
    104,
    107,
    109,
    110,
    116,
    117,
    118,
    119,
    121,
    123,
    125,
    131,
    134,
]
LIT += [135, 139, 140, 141, 144, *range(147, 160), 161, 162, 163, 164, 165, 168, 170]
LIT += [*range(171, 201), 202, 205, *range(206, 212)]
DIM_RED = "sc1002"  # its camera shows the red LED as a dull glow that was left blank

folder, file = Path(sys.argv[1]), Path(sys.argv[2])
placed = pd.read_csv(folder / "look_placed.csv")
blank = pd.read_csv(folder / "look_blank.csv")
every = pd.read_csv(folder / "blank_light.csv")
columns = ["image_id", "keypoint", "x", "y"]

moved = placed.loc[MOVE, columns]
middle, tip = MID_IS_TIP
assert placed.image_id[middle] == placed.image_id[tip]
old = placed.loc[middle]
swapped = pd.DataFrame(
    [(old.image_id, "tailTip", old.x_label, old.y_label)], columns=columns
)
removed = placed.loc[REMOVE, ["image_id", "keypoint"]]
lit = blank.loc[LIT, ["image_id", "keypoint"]]
dim = every[(every.animal == DIM_RED) & (every.keypoint == "redLED_C")]
new = pd.concat([moved, swapped, removed, lit, dim[["image_id", "keypoint"]]])
new = new.drop_duplicates(["image_id", "keypoint"])
before = pd.read_csv(file)
new = new.merge(before[["image_id", "keypoint"]], how="left", indicator=True)
new = new[new.pop("_merge") == "left_only"].round(1).assign(decided_by="claude")
pd.concat([before, new]).to_csv(file, index=False)
print(f"{len(moved) + 1} moved, {len(removed)} removed, {len(new)} new corrections")
print(f"{new.image_id.nunique()} frames")
