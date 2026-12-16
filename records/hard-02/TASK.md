# Label the LEDs in hard frames

`crops/NNN.png` are 800-pixel crops around a rat wearing a headstage with a red and a green LED.
They were picked because the LEDs may be reflected, covered or turned away; some are ordinary.
Read `labelling-guide.md` first. Label only `greenLED` and `redLED`.

For every frame, enlarge the head region (3x or more) and judge each LED separately.
- `placed`: the real LED's light is visible. Give its centre in crop pixels.
- `hidden`: it is not visible. Do not infer it from the other LED.
- Some cameras are dim: there the LEDs are a dull orange glow and a small teal spot, not bright lights.
- A reflection is not the LED. Find the one on the rat's head.

Write `out/<batch>.json`:

    {"frames": {"200": {"greenLED": {"state": "placed", "x": 412, "y": 388, "confidence": 0.9},
                        "redLED": {"state": "hidden", "confidence": 0.8}}},
     "tags": {"200": ["reflection"]}}

`confidence` is your honest chance that the state is right and, if placed, that the point is on the
real LED. A person looks at everything below 0.7, so do not round up.

Tags, all that apply, or an empty list:
- `reflection`: LED light visible away from the LED, as a mirror image or a patch on a wall or floor
- `led_covered`: a wire, cable or beam hides an LED
- `led_tilted`: an LED is out of view with nothing covering it
- `wire_near`: a wire or cable passes within a few LED widths of an LED
- `tail_hidden`: the tail base cannot be seen

Draw your points on the enlarged heads once and look at them before finishing.
