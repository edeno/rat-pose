# Model card: shared-2

One model for the lab's implanted rats, filmed from above. [using-the-model.md](using-the-model.md) says
how to run it and [notes.md](notes.md) how it was made. The first one is in
[model-card-shared-1.md](model-card-shared-1.md).

## In short

- **The lights, in nine rats it had never seen: 98% right** without labelling. Five of them ran in the fan and spoke
  mazes, of which it had learned 40 labelled frames each from another rat. All its gain over `shared-1` is there.
  In the other four rats it is as good as `shared-1`: 181 against 183 of 185.
- **Hips and tail base: 80% right in all, 91% without L12**, the one rat where it failed outright (slanted camera,
  infrared light).
- **Nine labelled frames repaired L12**: hips and tail base from 3-10% to 89-94%, in the same recording. That is one
  rat. How long it lasts on other days was not tested.

"Right" means that the model is confident (0.5 or more) and within a tenth of the rat's body length, which is the
distance from the lights to the tail base in a stretched-out rat, 88 to 150 pixels here.

## What it is

Two networks from DeepLabCut 3.0.3 (PyTorch), used one after the other:

| Part | Network | Job |
| --- | --- | --- |
| Rat finder | Faster R-CNN, started from SuperAnimal | draws a box around the rat in the whole picture |
| Pose model | HRNet-w32, started from SuperAnimal-TopViewMouse | places the points inside a 256 px cut-out of that box |

The pose model also sees how much each pixel differs from the video's empty scene. Tracking a video keeps
the finder's five best boxes in each frame and follows the path that fits one moving animal.

Version `shared-2-4885245d`. MD5 of `pose.pt` 084eecd27525adeab5ccd53b9efd5333, of `finder.pt` 0a03d99295f30e87efd4d3cd648b1346.

## The points

Exact definitions with their reasons are in [standard-points.md](standard-points.md), and how to click them in
[labelling-guide.md](labelling-guide.md). Left and right are the rat's own.

| Point | Where |
| --- | --- |
| `greenLED`, `redLED_C` | the middle of each light; of a half ring, the middle of its arc |
| `nose`, `earL`, `earR` | tip of the snout, middle of each ear |
| `spine1`, `spine2` | midline between the shoulders, and at the rear of the shoulder blades |
| `hindJointL`, `hindJointR` | the hip: the outer edge of the body where the haunch is widest |
| `tailBase`, `tailMid`, `tailTip` | where the tail leaves the body, halfway along it, its end |
| `redLED_L`, `redLED_R` | the side red lights, on headstages with three |

**The hip has moved** since `shared-1`, from the middle of the flank to the haunch, about 0.13 body lengths
further back. Do not mix hips of the two versions. `head` is no longer trained: use the middle of the lights.
Ignore `whiteLED`, `spine3` to `spine5` and the paws, which had no labels or almost none.

## How well it works

Thirteen rats that no version had trained on, one recording each, 24 random frames per recording. Two Claude
labellers placed the points separately, without seeing any model's; the points they agree on are scored. How
to pass was written down before any score.

| Rat | Rig | Lights right | Hips and tail base right |
| --- | --- | --- | --- |
| Fievel | fan maze | 47 of 48 (98%) | 13 of 16 (81%) |
| Pippin | fan maze | 48 of 48 (100%) | - |
| Remy | fan maze | 47 of 48 (98%) | 38 of 42 (90%) |
| Julio | spoke maze | 44 of 44 (100%) | 6 of 7 |
| Klein | spoke maze | 38 of 40 (95%) | - |
| SC18 | haight rooms | - | 59 of 69 (86%) |
| SC94 | haight rooms | - | 66 of 71 (93%) |
| Fern | haight rooms, first with ring lights | 48 of 48 (100%) | 64 of 67 (96%) |
| Shylu | hexagonal maze, first with ring lights | 43 of 45 (96%) | 48 of 50 (96%) |
| Laurent | a single track, **new** | 48 of 48 (100%) | 64 of 66 (97%) |
| Isaac | a dark room, **new** | 42 of 44 (95%) | - |
| L19 | another fork maze, **new** | - | 58 of 67 (87%) |
| L12 | another fork maze, slanted camera, **new** | - | 2 of 63 (3%) |
| **All** | | **405 of 413 (98%)** | **420 of 523**; without L12 418 of 460 (91%) |

SC18, SC94, L12 and L19 do not wear a red and a green light. A dash means that the body is too dark to judge: five labels or fewer, which the last row counts.
The mark for the body was 85% in a rat. L12 missed it, and so did Fievel, with 16 labels.
The frames of one rat are alike, so judge by the number of rats, nine for the lights, and not by the 413 labels.
A second training with another random start gives 406 of 413 and 428 of 523.

- **Against `shared-1`** on the same frames: lights 405 of 413 against 369. The gain is in the fan and spoke mazes
  (Pippin 48 of 48 against 31, Julio 44 of 44 against 35). In the four rats of the other rigs the two are level, and
  `shared-1` has two lights more in Shylu and one more in Isaac. Tail base is level too, 135 of 160 against 134.
  Hips cannot be compared, because their definition moved.
- **It missed one of the marks set before the test.** To replace `shared-1` it had to find lights at least as often in
  the known rigs (224 of 228 against 186: met) and be at most one light short in any recording. In Shylu it is two
  short: the points lie right, beside a reflection, but with a confidence of 0.29 and 0.36. The second training is one
  short there. It is recommended all the same, for the 36 lights it gains.
- **Other points, without L12**: spine 86%, tail middle 97%, tail tip 96%. Too few noses and ears could be
  seen to score them (2 and 8), so they are not tested here.
- **Steadiness**: over whole recordings, the lights jump by half a body length between two frames 78 times in
  Pippin's 54,000 frames (a clear wall mirrors its lights; `shared-1` 1,648 times), and at most 27 times in the other
  eight rats with lights (`shared-1` up to 1,095).

## Where it is weak

- **A camera at a slant, infrared light, a dark-headed rat without lights** (L12). It fails there without labels.
  After ten labelled frames the body is right, but the nose and ears are still guesses, sometimes confident ones.
- **Reflections beside the rat.** Where a ring of lights stands next to its reflection in a clear wall, the
  model can change between them for a second or two. Cleaned tracks leave the lights out there.
- **A dark room** (Isaac): both lights in 93% of frames, `shared-1` in 96%; the second training in 89%.
- **Hidden lights are left out**, for instance under an overhead bar. That is meant: other models may put a
  confident guess there.
- **White lights.** A rat with one white light gets a red or green one on it at random.
- **The body in dark mazes** (fan maze, spoke maze) is found only now and then.
- **A rat doubled over in the dark**: the hips can change sides in a few frames in a thousand.
- **The home box**: only 174 frames of three rats to learn from.
- **Only rats seen from above.** Views from the side or below are not covered.

## What it learned from

27,576 labelled frames of 58 rats, of which the pose model could use 27,138 (the others have only points that were
retired or redefined), from the lab's DeepLabCut projects and our own rounds; people's labels for the
lights, tail base, ears and spine, and 1,415 hips in 779 frames that we labelled anew by one definition. Mostly fork
maze (8,332 frames), sleep box (5,432), haight-right (3,283), fork track (2,573), hexmaze (2,434) and maze (2,125); also
haight-left, y-maze, linear track, home box, and 40 frames each of the fan maze and the spoke maze.

## Repeating it

`next` and `next_finder` in [reproduce.md](reproduce.md): dataset `data-next`, pose 30 epochs, finder 10.
`model.json` in the model folder has the settings, the commit and the checksums of data and weights.

## Licence

The weights started from SuperAnimal, whose licence does not allow commercial use.
