# Labelling guide

Where each point goes on a rat seen from above, following how the lab's existing labels were
placed, except for the hip: it is now on the haunch, and older projects have it further forward, on the
middle of the flank, so do not mix their hip labels with new ones. The lab has no written rules that we found, so check with whoever labelled a project before
assuming its names match these. **Left and right are the rat's own**, seen from above: if it faces the top of the image,
its left is on the left; if it faces right, its left is at the top.

## Placed, hidden, or left out

- **placed**: you can see the point, or its edges show around something thin and its position is clear
  to within about a tenth of the body length.
- **hidden**: it is covered, dark or outside the picture, and you would be guessing.
- **Ears and nose beside or under the implant**: place them only if you can see part of them or
  their outline. Otherwise they are hidden, even if the head shows roughly where they must be.
- **Under a bar, rail, carriage or cable**: leave the point out, even if you see the body or the tail on
  both sides of it and can guess where it is. A tail that disappears under a bar does not end there: look
  for it on the other side. If you do not see its end, leave out the tip, and the middle too.
- A faint line away from the body is not proof of a tail. Leave it out unless you can follow it to the rat.
- Otherwise leave a point out only if this guide does not cover what you see. Say why in your notes.

Work out which way the rat faces first: the LEDs are on the head, the tail is at the other end.

The LEDs sit on a headstage on top of the head. When the rat bends or tilts its head, one or both
can turn out of view with nothing covering them. Those are **hidden**. Do not guess from the other
LED.

## Points

Place every point by what you see in the picture, never by measuring a distance from the LEDs or
from another point. Left and right are the rat's own.

| Name | Where |
| --- | --- |
| `greenLED` | centre of the green LED's light. It often looks cyan or blue-white. If it is a ring or row of lights, the middle of the green ones. |
| `redLED_C` | centre of the red LED's light. It often looks pink or white with a red edge. If it is a ring or row of lights, the middle of the red ones. |
| `redLED_L`, `redLED_R` | the side red lights, on headstages with three. Not yet checked with the people who used them. |
| `nose` | tip of the snout. Usually in front of the front LED and often under the implant, then hidden. |
| `earL`, `earR` | middle of each ear, beside the back of the implant. |
| `head` | the middle of the LEDs. Not saved in tracks, so do not add more: it repeats the LEDs. |
| `back` | on the midline of the back. Its place varies between labels, so do not add more until someone defines it. Not saved in tracks. |
| `hoodBase` | middle of the neck, where the back edge of the implant or hood meets the body. Used in other projects than `spine1` and `spine2`, and lies about between them. Not saved in tracks, so do not add more. |
| `spine1` | on the midline of the back, between the shoulders: where the neck ends and the trunk begins. |
| `spine2` | on the midline of the back at the rear of the shoulder blades: a short step behind `spine1`, about half a head's width. Follow the body's curve if the rat is bent. |
| `hindJointL`, `hindJointR` | the hip: find where the haunch (the rear of the body, over the hind legs) is widest, and mark the outer edge of the body there on each side. Not the edge of a white patch of fur, not the middle of the flank, and not a hind paw. |
| `hindlimbL`, `hindlimbR` | hind paw, when it shows beside the body. Usually hidden. |
| `forelimbL`, `forelimbR` | front paw, when it shows beside the head or shoulder. |
| `tailBase` | where the tail leaves the body, not where the white fur ends. The rump is often black and hard to see against the floor. |
| `tailMid` | halfway along the tail, measured along its curve. |
| `tailTip` | end of the tail. |

## What misleads

- **Reflections.** A floor, wall or glass can show a second pair of LEDs. The real pair is on the
  rat's head, and brighter. Clear walls beside a track can mirror the lights so well that a brightened
  picture shows two alike: look at the picture as it was filmed. There the real lights are larger and
  thicker, the copy thinner, in smaller separate dots. Take both lights from the same pair. If you
  cannot tell which pair is real, leave both lights out and say so in your notes. In a project for
  `rat-pose adapt`, delete **every** point of that frame instead: it is then skipped, while a frame that
  lacks only its lights teaches the model that they are not there.
- **Rings of lights.** Some headstages carry half a ring of red and half a ring of green. Mark the
  middle of each half's arc, not its brightest piece. Seen from the side only the two ends of a half may show:
  mark the place midway between them. If only one end shows, the light is hidden.
- **Cables.** The tether starts at the implant, the tail at the rump. Cables are often thicker,
  brighter or looped. Orange cable is not the red LED. But the red LED can
  sit right beside it: look for a round glow, often on the end of a pale headstage, that is wider than
  the cable or off its line.
- **White fur.** Many of these rats are black and white. The body reaches beyond the white part.
- **Curled rats.** The tail may wrap around the body, with its tip near the head.
