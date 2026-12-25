# Label six body points on rats seen from above

`crops/NNN.png` are 800-pixel crops of a rat in a large room, brightened, with yellow marks
along the edges every 100 pixels. The rat is small in the crop: about 160 pixels from head to
tail base. It wears a headstage with a green and a red LED, and a cable runs up from its head.
`near/NNN.png` is the middle of the same crop enlarged; its marks are in the crop's pixels
(every 10, numbered every 50), so positions read from it are already crop pixels.

Read `labelling-guide.md` first, then look at `examples.png`: people's labels of the same six
points, drawn on frames from other rooms.

Label only these six points, for every frame you were given:
`greenLED`, `redLED_C`, `tailBase`, `tailTip`, `hindJointL`, `hindJointR`.

For every frame:
1. Open `crops/NNN.png`, then `near/NNN.png`, with the Read tool. Find the LEDs, then the body,
   then the tail. These rats are black and white: the body often shows as white flank patches
   with a dark back and a dark rump. Reward tubing and cables are common and can look like a tail.
2. If the tail or anything else you need lies outside `near`, or is too dark, enlarge it:
   `python enlarge.py NNN X0 Y0 X1 Y1 NAME [BRIGHTER]` writes `out/NAME.png` (see the top of
   `enlarge.py`). Write no scripts of your own and save nothing outside `out/`.
3. Decide which way the rat faces before naming left and right. Left and right are the rat's own.
4. Place by looking. Open no files outside this folder.
5. Check once: `python enlarge.py NNN X0 Y0 X1 Y1 NAME 1 tailBase:300:470 hindJointL:330:480 ...`
   draws your points. Look at the picture and correct them if needed.

For each point give a state:
- `placed`: you can see it, and its position is clear to about a tenth of the body length.
- `hidden`: it is covered, too dark to see, or outside the picture, and you would be guessing.
A hip is the outer edge of the body on the haunch, about 60% of the way from the LEDs to the
tail base. If you cannot follow the tail from the rump to its end, the tip is `hidden`. Do not
guess it from the direction of the body.

Write the file you were told to write in `out/`, x and y in pixels of the 800 x 800 crop:

    {"frames": {"003": {"greenLED": {"state": "placed", "x": 412, "y": 388, "confidence": 0.9},
                        "redLED_C": {"state": "placed", "x": 425, "y": 380, "confidence": 0.9},
                        "tailBase": {"state": "placed", "x": 300, "y": 470, "confidence": 0.7},
                        "tailTip": {"state": "hidden", "confidence": 0.6},
                        "hindJointL": {"state": "placed", "x": 330, "y": 480, "confidence": 0.5},
                        "hindJointR": {"state": "placed", "x": 310, "y": 440, "confidence": 0.5}}},
     "notes": {"003": "tail runs under the track edge after about 40 pixels"}}

`confidence` is your honest chance, 0 to 1, that a placed point is within a tenth of a body
length (about 16 crop pixels) of where a careful person would put it, or that a hidden point
would also be called hidden by a careful person. Do not round up. Give all six points for
every frame, and a short note wherever something was unclear.
