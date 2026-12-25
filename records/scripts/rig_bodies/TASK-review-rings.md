# Check the lights that others marked on rats in dark mazes

Somebody labelled the two lights, and sometimes body points, on these pictures. Your job is to find the labels that are
wrong. Some are. Do not assume a label is right because it is there, and do not call one wrong
because you were asked to look for errors: judge each by the picture.

- `plain/NNN.png`: the rat without any labels. `marked/NNN.png`: the same view with the labels
  drawn. Marks along the edges are in pixels of the whole crop, `crops/NNN.png` (800 x 800).
- `labels.md` gives every label's place in crop pixels, and how many crop pixels a tenth of
  this rat's body length is.
- `labelling-guide.md` says where each point belongs. Read it first.

The rat wears a ring of small lights, one half red and one half green. `redLED_C` belongs at the middle of
the red half and `greenLED` at the middle of the green half, midway between the two ends of that half along its
curve. When only the two ends of a half show, it belongs midway between them. Clear walls mirror the
ring: the real one is larger and thicker, its lights running together, a copy thinner, in smaller separate
dots; both labels must be on the real one. Glow on floors and plates, and the white or yellow lamps of the
reward wells, are not the rat's lights. The pictures are as they were filmed; BRIGHTER 0.4 shows the maze.

For every frame:
1. Open `plain/NNN.png` first. Work out which way the rat faces (the LEDs are on its head) and
   find its outline, and decide where the points belong, before you look at the labels.
2. Open `marked/NNN.png` and compare, point by point.
3. If something is dark or small, enlarge it: `enlarge.py NNN X0 Y0 X1 Y1 NAME [BRIGHTER]
   [POINT:X:Y ...]` writes `out/NAME.png` (BRIGHTER 0.6 lightens dark parts; POINT:X:Y draws a
   point at crop pixels).
4. Left and right are the rat's own: with its nose pointing up the picture, its left is on the
   left.

Give each label one verdict:
- `ok`: within about a tenth of a body length of where the guide puts it.
- `off`: further away than that. Give `x` and `y`, in crop pixels, where it belongs.
- `unsure`: the picture does not show where it belongs, so nobody could tell.

A left point on the right side, or the other way round, is `off`.

Write the file you were told to write in `out/`:

    {"003": {"spine1": {"verdict": "ok"},
             "hindJointL": {"verdict": "off", "x": 402, "y": 455, "why": "on the shoulder"},
             "tailTip": {"verdict": "unsure", "why": "tail goes under the track"}}}

Every label listed in `labels.md` for your frames needs a verdict, and `off` and `unsure` a
short reason.
