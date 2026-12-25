# Add body points to rats seen from above

`crops/NNN.png` are 800-pixel crops of a rat, brightened, with yellow marks along the edges
every 100 pixels. The rat is small in the crop: about 160 pixels from head to tail base. It
wears a headstage with a green and a red LED (a few rats have only one), and a cable runs up
from its head. `near/NNN.png` is the middle of the same crop enlarged; its marks are in the
crop's pixels (every 10, numbered every 50), so positions read from it are already crop pixels.

People already labelled some points in every frame. `known.md` gives them in crop pixels:
KNOWN_POINTS. Take them as right and do not label them again.

Read `labelling-guide.md` first, then look at `examples.png`: people's labels of the same
points, drawn on frames from another room.

Label only these points, for every frame you were given:
ASKED_POINTS.

For every frame:
1. Open `crops/NNN.png`, then `near/NNN.png`, with the Read tool, and find the known points in
   them. Then find the outline of the whole rat: head, shoulders, trunk, haunches, rump, tail.
2. If the tail or anything else you need lies outside `near`, or is too dark, enlarge it:
   `python enlarge.py NNN X0 Y0 X1 Y1 NAME [BRIGHTER]` writes `out/NAME.png` (see the top of
   `enlarge.py`). Start every NAME with the prefix you were given. Write no scripts of your own
   and save nothing outside `out/`.
3. Left and right are the rat's own: with the rat's nose pointing up the picture, its left is on
   the left.
4. Place each point where you see that part of the body, as the guide describes it. Do not
   place a point by measuring a distance from the LEDs or from another point. Open no files
   outside this folder.
5. Check once: `python enlarge.py NNN X0 Y0 X1 Y1 NAME 1 spine1:300:470 hindJointL:330:480 ...`
   draws your points. Look at the picture and correct them if needed.

For each point give a state:
- `placed`: you can see it, and its position is clear to about a tenth of the body length.
- `hidden`: it is covered, too dark to see, or outside the picture, and you would be guessing.

Write the file you were told to write in `out/`, x and y in pixels of the 800 x 800 crop:

    {"frames": {"003": {"nose": {"state": "hidden", "confidence": 0.7},
                        "earL": {"state": "placed", "x": 405, "y": 396, "confidence": 0.5},
                        "spine1": {"state": "placed", "x": 392, "y": 410, "confidence": 0.6},
                        "tailTip": {"state": "hidden", "confidence": 0.6}}},
     "notes": {"003": "tail runs under the track edge after about 40 pixels"}}

(the example shows four points; give every point of your list). `confidence` is your honest
chance, 0 to 1, that a placed point is within a tenth of a body length (about 16 crop pixels)
of where a careful person would put it, or that a hidden point would also be called hidden by
a careful person. Do not round up. Give every point of the list for every frame, and a short
note wherever something was unclear.
