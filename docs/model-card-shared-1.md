# Model card: shared-1

The first shared model for the lab's implanted rats, filmed from above. [using-the-model.md](using-the-model.md)
says how to run it, and [notes.md](notes.md) how it was made and what we learned.

## What it is

Two networks from DeepLabCut 3.0.3 (PyTorch), used one after the other:

| Part | Network | Job |
| --- | --- | --- |
| Rat finder | Faster R-CNN, started from SuperAnimal | draws a box around the rat in the whole picture |
| Pose model | HRNet-w32, started from SuperAnimal-TopViewMouse | places the points inside a 256 px cut-out of that box |

The pose model also sees how much each pixel differs from the video's empty scene. Tracking a video keeps
the finder's five best boxes in each frame and follows the path that fits one moving animal.

Version `shared-1-4c6910d6`. MD5 of `pose.pt` 602273097e825d14df503f63a452f384, of `finder.pt`
9bbced302cfc681e60b8a9e91731a9a6.

Points it places: `greenLED`, `redLED_C`, `redLED_L`, `redLED_R`, `earL`, `earR`, `nose`, `head`,
`hoodBase`, `spine1`, `spine2`, `back`, `hindJointL`, `hindJointR` (the hips), `tailBase`, `tailMid`,
`tailTip`. It also puts out `whiteLED`, `spine3` to `spine5` and the paws, which had almost no labels:
ignore them.

## What it learned from

27,429 labelled frames of 56 rats in 671 videos, from the lab's DeepLabCut projects (about 117,400 points
labelled by people) and 296 frames of hard moments that we labelled ourselves. Our own frames were drafted
by models and Claude and checked by a person or by Claude.

| Rig | Frames | Rats |
| --- | --- | --- |
| fork-maze | 8,331 | 17 |
| sleep-box | 5,405 | 29 |
| haight-right | 3,257 | 16 |
| fork-track | 2,588 | 7 |
| hexmaze | 2,450 | 1 |
| maze | 2,140 | 4 |
| haight-left | 1,001 | 7 |
| y-maze, linear-track, home-box, saleft, saright, open-field | 80 to 334 each | 1 to 3 each |

How many frames have each point: the LEDs about 25,400, tail base 22,300, `head` and `back` 7,400, tail tip
4,400, hips 3,400, tail middle 3,100, spine, ears and `hoodBase` 1,400 to 2,100, nose 1,600.

Not in it: rats with a white LED (9 rats), and views from the side or below.

## How well it works

The released weights were trained on every labelled frame we have, so no frame is left to score them on.
The numbers below are from the same recipe trained without the test rats and rigs (`final_both`), scored
once on them. A point is *usable* if the model is confident and within a tenth of the rat's body length,
and *wrong* if it is confident and more than a quarter off, or confident about a point that is hidden.

**A new rat in a rig the model knows** (6 rats, 1,129 frames), without any labelling:

| | Usable | Range over rats and videos |
| --- | --- | --- |
| Rat found | 99.3% | |
| Green LED | 99.1% | 97.4 to 100 |
| Red LED | 97.4% | 92.0 to 100 |
| Ears, spine, hips | 96 to 100% | |
| Nose | 90% | |
| Tail base | 86.1% | 68.6 to 99.3 |
| Tail tip | 70% | 38 to 97 |
| Tail middle | 47% | two rats |
| Wrong, all points | 0.7% | 0.2 to 1.3 |

Over rats, rigs and points it was usable in 80.5% without labelling, against 59.7% for the best of the
lab's own models and 62.0% for a model trained on 50 frames of that rat alone.

**A rig the model has not seen** (3 rigs, 12 rats, 7,178 frames) depends on the rig:

| Rig | Rat found | Green, red LED usable |
| --- | --- | --- |
| hexmaze | 99.4% | 97.6, 97.0% |
| maze | 89.0% | 93.2, 98.7% |
| fork-track | 55.9% | 54.1, 47.7% |

In fork-track the rat finder settled on a syringe pump and cables. Labelled frames of the rig repair that:
with 10 frames of one rat the rat was found in 89 to 99.5% of frames of its other videos, and with 50 in
94.5 to 100%, with the LEDs usable in 91 to 100% and the tail base in 85 to 98% (7 rats, one pick of frames
each). The released weights have seen these three rigs, so this is what to expect in the next new one.

**The released weights on whole recordings.** With no frames left to score, they were compared with the
scored model on recordings:

- Four videos of the validation rats (164,725 frames): both LEDs found in 93.2 to 99.0% of frames by video,
  against 93.1 to 99.1%. Frames with an impossible pose (a jump, LEDs too far apart, sides swapped): 510
  against 556.
- Four fork-track recordings of two rats (117,742 frames): both LEDs found in 73 to 98% of frames by
  recording, against 8 to 95%. The rat is in the box in all 180 labelled frames, against 39%. The released
  weights learned from those frames, so this shows that the rig was learned, not how a new one will go.
- In the validation videos the released rat finder and the scored one (`room`) agree: where both find the
  LEDs they are under 8 px apart (median 0.2 to 0.4), and each finds them in 0.1 to 0.4% of frames where the other does not.

## Where it is weak

- **A new rig.** Watch the clip. If the points sit on equipment, let the rat finder teach itself the rig
  (`rat-pose adapt --tracked`, no labels), and label 10 to 50 frames if the points are still off.
- **The home box.** Only 155 frames. For a new rat the tail base was usable in a third of frames and the red
  LED in 58%, and 50 labelled frames did not help the tail base.
- **Sleep boxes.** Tail base usable in 59% for a new rat: a curled-up rat hides it. Hips and spine are worse
  in the dark.
- **The tail.** The tip and middle are the least reliable points. Check them on your own video.
- **Covered and tilted LEDs.** In 57 hard frames the model was rarely wrong (2 of 109 points) but often gave no
  LED. A hidden green LED is sometimes put on white fur or a reflection.
- **People.** The rat finder follows a person in a few frames.
- **Confident and wrong** happens in about 1 of 140 points. Cleaned tracks drop unsure points and brief
  jumps, but only a person watching the clip sees a steady mistake.

## Adapting it

`rat-pose adapt` continues both parts on 10 to 50 labelled frames of one rat, in a few minutes. For a new
rat in a known rig, 50 frames added 2 points on average (80.5 to 82.9%), and 10 none. Some picks of 10
frames made a rat slightly worse, so keep a video out and compare. An adapted version is for that rat.

`rat-pose adapt --tracked` needs no labels: the rat finder learns 50 frames of the rat's own recordings in
which the model was sure of the rat. Tried after the fact in two of the test rigs, from the scored model:
the rat was found in 91 to 99% of frames, against 16 to 83% before. The pose model is not changed by it.

## Repeating it

Trained with `records/scripts/release/train.sh` on the dataset `data-final`: pose 30 epochs with varied
and mirrored images, a roomy 256 px crop, the empty scene and our own frames shown ten times; finder 10
epochs. `model.json` in the model folder has the settings, the commit and the checksums of data and weights.
[reproduce.md](reproduce.md) lists every command.

## Licence

The weights started from SuperAnimal, whose licence does not allow commercial use.
