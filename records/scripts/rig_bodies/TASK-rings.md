# Add lights and body points to a rat in a dark maze

`crops/NNN.png` are 800-pixel crops of a dark maze seen from above, brightened, with yellow marks along
the edges every 100 pixels. The rat is small in the crop: about 160 pixels from head to tail base when it
is stretched out. It is often too dark to see, and only its lights show. It wears a headstage with a ring
of small lights: one half of the ring is red, the other half green. `near/NNN.png` is the middle of the same
crop enlarged; its marks are in the crop's pixels (every 10, numbered every 50), so positions read from it
are already crop pixels. `lights/NNN.png` is the same middle without brightening, with the same marks: use it
to place the lights, whose shape the brightening washes out. (`crops/NNN-raw.png` is the whole crop without
brightening; the frame name `NNN-raw` works in `enlarge.py` too.)

**The lights matter most here.** Two things make them hard:

- **They are half rings, not spots.** Place `redLED_C` at the middle of the red half and `greenLED` at the
  middle of the green half, midway between the two ends of that half along its curve: not at its brightest
  piece, and not at the centre of the whole ring. When the head is tilted, a half can be broken into pieces,
  or only its two ends may show at the edges of the other colour: mark the place midway between the ends. If
  only one end of a half shows, that light is hidden.
- **The clear walls of the track mirror them.** You will often see the ring twice, sometimes three times, side
  by side. Compare them in `lights/NNN.png`, never in the brightened pictures, where they look alike. The
  real ring is the larger and thicker one, its lights running together; a copy is thinner, in smaller
  separate dots. The floor and the pale plates also glow red and green: that glow is not a light. Both lights
  must come from the same ring. If you cannot tell which ring is real, call both lights hidden and say so in
  the notes.

Read `labelling-guide.md` first, then look at `examples.png`: labels of the same points, drawn on
frames from another room.

Label only these points, for every frame you were given:
ASKED_POINTS.

For every frame:
1. Open `crops/NNN.png`, `near/NNN.png` and `lights/NNN.png` with the Read tool. Find the real ring
   and place its two halves. Then
   look for the body with BRIGHTER 0.4 or less: tail, rump, haunches, trunk, shoulders. The red half of
   the ring is nearer to the body than the green one. Do not assume that the body lies behind the
   LEDs in a straight line, and place no point where you see only darkness.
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
   draws your points (`NNN-raw` for the lights). Look at the picture and correct them if needed.

For each point give a state:
- `placed`: you can see it, and its position is clear to about a tenth of the body length.
- `hidden`: it is covered, too dark to see, or outside the picture, and you would be guessing.

Bright yellow or white spots in and beside the tracks are lamps of the reward wells, not the rat's lights. A
lamp can shine over part of the ring: go by the parts of the half that you see on either side of it.
In a few pictures the rat may not be there, or both lights may be covered: then every point is hidden.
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
