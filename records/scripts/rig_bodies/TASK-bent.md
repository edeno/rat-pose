# Add body points to rats seen from above

`crops/NNN.png` are 800-pixel crops of a rat, brightened, with yellow marks along the edges
every 100 pixels. The rat is small in the crop: about 160 pixels from head to tail base when it
is stretched out. It may also be doubled over, grooming or feeding,
with its rear beside or under its head. It wears a headstage with a green and a red LED, and a
cable runs up from its head. `near/NNN.png` is the middle of the same crop enlarged; its marks are in the
crop's pixels (every 10, numbered every 50), so positions read from it are already crop pixels.

Read `labelling-guide.md` first, then look at `examples.png`: labels of the same points, drawn on
frames from another room.

Label only these points, for every frame you were given:
ASKED_POINTS.

For every frame:
1. Open `crops/NNN.png`, then `near/NNN.png`, with the Read tool, and find the two LEDs. Then
   find the tail and follow it to the body: where it joins is the rear, whichever side of the
   head that is. Then find the rest of the outline: rump, haunches, trunk, shoulders. The trunk
   may be bent sharply between them. Do not assume that the body lies behind the LEDs in a
   straight line.
2. If the tail or anything else you need lies outside `near`, or is too dark, enlarge it:
   `python enlarge.py NNN X0 Y0 X1 Y1 NAME [BRIGHTER]` writes `out/NAME.png` (see the top of
   `enlarge.py`). Start every NAME with the prefix you were given. Write no scripts of your own
   and save nothing outside `out/`.
3. Left and right are the rat's own: with the rat's nose pointing up the picture, its left is on
   the left. In a bent rat, tell the left hip from the right by the way the rear points, from the
   tail base towards the trunk, not by the way the head points.
4. Place each point where you see that part of the body, as the guide describes it. Do not
   place a point by measuring a distance from the LEDs or from another point. Open no files
   outside this folder.
5. Check once: `python enlarge.py NNN X0 Y0 X1 Y1 NAME 1 spine1:300:470 hindJointL:330:480 ...`
   draws your points. Look at the picture and correct them if needed.

For each point give a state:
- `placed`: you can see it, and its position is clear to about a tenth of the body length.
- `hidden`: it is covered, too dark to see, or outside the picture, and you would be guessing.

The LEDs: place each at the middle of its light. The red one (`redLED_C`) is often dimmer.
Some rats wear no LEDs: then both are hidden. A white plate or cap on the head, a glint and
the lamp of a reward well are not LEDs.
The very bright square block at the end of some tracks is a reward well, not white fur.
A tail base that lies under the rat or behind equipment is hidden, unless its place is clear
from the tail and the rump you see on either side of it.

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
