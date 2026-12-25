# A standard set of points for the lab's rats (draft)

Draft of 2026-12-19; hips and spine settled 2026-12-22 (see "Settled definitions"). The dataset on disk
is unchanged: training with `--standard` follows this page. Places are measured from the lab's own labels
(`records/scripts/release/label_places.py`, `point_shift.py`; 145 label projects, 76 rats): 0 is the
middle of the two lights, 1 the tail base, and "to the side" is the distance from that line, both in
body lengths. A place is a measurement of where labels fell, never an instruction for where to click.

## Two layers

A person, 2026-12-19: the points people use should refer to the animal, not to a colour. Agreed form:

1. **What the model finds** keeps the names below, lights by colour. Colour is what shows: in dark frames
   the two lights are often all there is, and nothing in the picture says which is in front.
2. **What people use is derived for each recording**: the head's position (the middle of the lights, which
   is what most projects meant by `head`), its direction (from the rear light to the front one), and which
   light is in front. The order can be read from the tracks: the light that is usually nearer the tail
   base is the rear one. On stored predictions that was right in 98 of 98 videos, among them 72 of two rigs
   the model had not seen; in the least clear video 88% of frames agreed. Spyglass
   already works out head position and direction from the lights, so this repository does not.

## Why names are not enough

Position V2 (Spyglass pull request 1648, read at `13c47af10`) keeps one curated list of body part names
(`BodyPart` in `position/v2/train.py`). It settles spelling: a project's names are matched ignoring case,
spaces and underscores, a lab project may only use names on the list, and only an admin can add one. It
holds no description of where a point is (the V1 table had a description column). The lab's projects
show what that leaves open: `head` is two spots, `forelimb` is a paw in some projects and the shoulder
in one, `hindlimb` is the paw for most labellers and the hip for one.

## The set

Every name but the two hips is on Position V2's list.

| Name | Where to click | Measured place | Labelled for | State of the labels |
| --- | --- | --- | --- | --- |
| `greenLED` | centre of the green light | | 59 rats | consistent |
| `redLED_C` | centre of the red light (the middle one if there are three) | | 58 rats | consistent |
| `tailBase` | where the tail leaves the body | 1 by definition | 64 rats | consistent; hard on a curled-up rat |
| `nose` | tip of the snout | 0.2 to 0.5 from the lights | 36 rats | not checked for place: it moves with the head |
| `earL`, `earR` | middle of each ear, the rat's own left and right | 0.12 to 0.15 behind the lights, 0.10 to 0.15 to the side | 37 to 39 rats | consistent (24 and 26 groups) |
| `spine1` | on the midline between the shoulders | 0.18 to 0.24 | 48 rats | consistent but for one rat |
| `spine2` | on the midline at the rear of the shoulder blades, a short step behind `spine1` | 0.28 to 0.38 | 49 rats | consistent but for one rat |
| `hindJointL`, `hindJointR` | the hip: the outer edge of the hindquarters where the haunch is widest | 0.72 to 0.78 along (two labellers, no figure given) | 10 rigs, about 460 frames, labelled 2026-12-22 | the 3,400 older labels under this name mark the middle of the flank (0.56 to 0.61) and are not trained as the hip |
| `spine3` | the middle of the back: on the midline, halfway along the trunk between shoulders and hips | 0.54 | 10 rigs, about 400 frames, labelled 2026-12-22 | on trial: placed reliably, but near what the points around it give unless the rat is bent |
| `spine4` | on the midline between the two hips, over the pelvis | 0.72 | the same | on trial: close to the middle of the hips; there in one frame of eight where a hip is not |
| `tailMid` | halfway along the tail, following its curve | 0.48 to 0.55 of the way from base to tip | 47 rats | consistent in all 30 groups |
| `tailTip` | the end of the tail | | 52 rats | consistent; often out of view |

Only where they show, and not asked of every project:

| Name | Where to click | Labelled for |
| --- | --- | --- |
| `forelimbL`, `forelimbR` | the front paw | 21 to 26 rats, mostly in frames left out of training |
| `hindlimbL`, `hindlimbR` | the hind paw | 11 to 14 rats |
| `redLED_L`, `redLED_R` | the side red lights of a headstage that has three | 6 rats |
| `whiteLED` | the light of a one-light headstage | 9 rats, none in training |
| `spine5` | the midline at five sixths (0.85); the same projects' `spine3` and `spine4` lie at 0.50 and 0.68 | 11 rats, 2 projects, left out of training |

## Settled definitions (2026-12-22)

The aim: definitions that are consistent and agree with anatomy, usable with Position V2, so that one
model serves most datasets and people label little.

- **The hip is the haunch.** Seen from above, the hind leg's thigh bulges out beside the rump, and the
  hip joint lies under it. The point is the outer edge of the body there, on each side. People's
  `hindJoint` labels are further forward, on the body's edge at the middle of the white flank patch
  (over the belly). On the same 30 frames, two labellers told only "the widest point of the haunch" were
  a median 0.13 body lengths behind people's labels (`rig_bodies/people_check.py`), and agreed with each
  other in 90 to 100%. The older labels stay in the dataset and are left out of training
  (`keypoints.yaml`, `redefined`).
- **The two spine points keep people's spots**, which labellers reproduce from the wording above (median
  0.06 to 0.07 body lengths from people's labels on 30 other frames; on 87 and 89 frames, a steady
  0.05 and 0.07 further back).
- **Why not place figures.** Every earlier Claude hip label had been given "about 60% of the way from the
  lights", which is people's flank spot. A labeller given a figure reproduces the figure, not the anatomy.

Against the points of DeepLabCut's SuperAnimal top-view mouse model, measured by running it on 399 of our
frames (`release/superanimal_places.py`; its answers on our rats are scattered, so these are rough):

| Ours | Nearest SuperAnimal point | Ours along | Theirs along |
| --- | --- | --- | --- |
| `spine1` | `neck` | 0.24 | 0.27 |
| `spine2` | `mid_back` | 0.35 | 0.37 |
| people's older `hindJoint` (flank) | between `midside` and `hip` | 0.56 to 0.61 | 0.48 and 0.68 |
| `hindJointL/R` (haunch) | `left_hip`, `right_hip` | 0.72 to 0.78 | 0.68 |
| `tailBase` | `tail_base` | 1 | 0.92 |

## Names to retire, and what happens to their labels

| Name | What it is in the labels | Proposal |
| --- | --- | --- |
| `head` | On the headstage between the lights (place 0.00) in most projects; on the snout in front of the headstage in the fork-track projects of marcus, peter and quil and part of three sleep-box projects (a fifth of 6,597 labels). | Retire. The first kind is the middle of the lights. Position V2 lists `head`; a model need not use it. |
| `back` | Somewhere between 0.17 and 0.48 by rat and rig, wide within a rat. | Retire. Not on Position V2's list. |
| `hoodBase` | The rear edge of the dark hood, 0.22 to 0.35. | Retire. Not on Position V2's list, and near `spine2`. |
| hex-maze `forelimbL/R` | The front ends of the white flanks (shoulders), both sides in all 299 frames. | Do not train or score as `forelimb`. |
| `hindlimbL/R` of one labeller | The hip. | Already mapped to `hindJointL/R` (`keypoints.yaml`, `by_scorer`). |

## What the standard still has to say

- **Which light is in front differs by headstage.** Green is in front for 63 rat and rig groups (fork-maze,
  both haight rigs, home box, most sleep-box rats). Red is in front for the fork track (7 rats), the maze
  (3), the y-maze (1) and 7 sleep-box rats. The names go by colour, so labels are consistent, but a head
  direction computed from "green to red" points backward for the second group. Either the session records
  which light is in front, or direction comes from body points.
- **No point on the lower back.** `spine1` and `spine2` are both in the front third. Behind them the set has
  the two hips and the tail base. `spine3` and `spine4` are on trial for this (both are on Position V2's
  list): two labellers agree on them in 97% of about 385 frames.
- **Left and right.** Ears and hips are on the same side under the same name in every group checked. That
  the side is the rat's own left has not been checked in the frames.

## Against Position V2's list

- On their list and in this set: all names above except the hips.
- In this set, not on their list: `hindJointL`, `hindJointR`. A lab project using them would be refused
  until an admin adds them.
- On their list, not in this set: `head` (two meanings), `driveFront`, `driveBack` (dropped from the
  dataset), and the example-project names.
- Their list has no descriptions and its default skeletons are lights only (`1LED`, `2LED`, `4LED`).
- Nothing has been raised with the pull request's author. A person in the lab decides when.
