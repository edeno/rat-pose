# Project notes

How the dataset and model are being made, what we learned, and what to watch. Update this when
something surprises us. Single decisions go in the [log](../records/log.md).

## Process so far

| Step | How to repeat it | Result |
| --- | --- | --- |
| 1. Merge the lab's labels | `rat-pose build-dataset` ([README](../README.md)) | 18,153 training frames with our own 296, 42 rats |
| 2. Hold out rats and rigs | `src/rat_pose/splits.yaml` | 3 validation rats, 6 new rats, 3 new rigs |
| 3. Score existing models | `predict_tf.py`, `train_one_animal.py`, `score_baselines.py` | [baselines](baselines.md) |
| 4. Test Claude as a labeller | `records/labelling-trial/` | [trial](drafting-trial.md): 89% of points right |
| 5. Build a hard test set | `records/hard-01/`, `records/hard-02/` | 149 frames, `src/rat_pose/hard_leds.csv` |
| 6. Train the shared model | `train_shared.py` | run `first`: 2.6 h on two GPUs |
| 7. Choose a saved version | `choose_snapshot.py` | pose 30, finder 10 of `room`, since the varied images |
| 8. Test the recipe on rigs left out of training | `--practice` runs, [reproduce](reproduce.md) | varied images and a roomy crop: 68 to 86% usable |
| 9. Label hard moments ourselves | `records/scripts/hard_500/`, `records/hard-500/` | 296 frames, then stopped: more did not help |
| 10. Check whole videos | `track_video.py`, `records/scripts/first_run/`, `records/scripts/finder/` | one rat followed through the video |
| 11. Adapt to one rat | `rat-pose adapt`, `records/scripts/adapting/` | [below](#adapting-to-one-rat) |
| 12. Check the riskiest labels | `records/scripts/label_check/` | 86 of 577 suspect points wrong, dataset `data-final` |
| 13. Choose the final recipe | `records/scripts/guide/compare.py` | [mirrored images and the empty scene](#choosing-the-final-recipe) |
| 14. Score the test rats and rigs, once | `score_test.py`, `records/scripts/release/` | [new rats 92% usable, new rigs 39%](#the-test-rats-and-rigs) |
| 15. Teach the rat finder a new rig | `rat-pose adapt`, `records/scripts/release/new_rig.sh` | [found in 94.5 to 100% of frames with 50 labelled frames](#a-rig-the-model-has-not-seen) |
| 16. Train on every rat and rig, and check on whole recordings | `records/scripts/release/train.sh`, `check_videos.sh`, `save_model.py` | `shared-1`: [model card](model-card.md) |

The model trained on every rat and rig (`release`, saved as `shared-1`) cannot be scored on labelled frames,
as none are left that it has not seen. Its [whole-recording checks](#the-released-weights) stand in for that.

Packages are pinned in `uv.lock` (DeepLabCut 3.0.3). `train_shared.py` saves its settings, seed, git
commit and checksums of the data in `run.json`. The one-rat baselines only save their settings.

The dataset is built from live projects, so building it again later can give more labels.
`records/dataset.md` has the checksums and counts of each build. Moving the repo breaks the
image paths in `data/`, which are absolute.

## Who labelled what

The runs up to `practice_vary_room384` were trained only on labels made by people: about 76,700 points
in training frames, of the 127,600 in the lab's projects. Later ones add our own frames (below), which start from a model's or Claude's draft.
Training adds one kind of label by rule: about 550 blank LEDs marked "not there" (see `hide_led_blanks`).

| Round | Frames | Labelled by | Checked by | Used for |
| --- | --- | --- | --- | --- |
| Pilot and trial | 25 + 100 | Claude, blind to human labels | scored against human labels | measuring Claude only |
| hard-01 | 19 | Claude, all points | a person, every frame | LED test labels |
| hard-02 | 130 | Claude, LEDs only, blind | compared with older labels; a person settled 4 frames | LED test labels |
| rear-01, rear-02 | 63 | models, then Claude | a person, every frame | training |
| light-01 | 50 | models, then Claude | a person 14 frames, Claude the 36 clear ones | training |
| wire-01 | 46, and 2 left from light-01 | models, then Claude | a person 10 frames, Claude the 38 clear ones | training |
| rear-03 | 44 | models, then Claude | a person 11 frames, Claude the 33 clear ones | training |
| rear-04 | 34 | models, then Claude | a person 6 frames, Claude the 28 clear ones | training |
| rear-05 | 57 | models, then Claude | a person 13 frames, Claude the 44 clear ones | training |

`added_labels.csv` holds the labels of the training rounds. For each point, `labeler` and `labeler_kind`
say what drafted it and `checked_by` who looked at it last.

`hard_leds.csv` is in original image pixels. Its `state` is `placed`, `hidden` or `unclear`. Drop the 15
`unclear` ones before scoring; `score` refuses them. `source` says whose label it is: `agreed`
(Claude and the older label), `checked` (a person), `claude` or `older`. 18 of the 149 frames are in videos
kept for adaptation, so `scoring_images` drops them. That leaves 131, with 19 covered LEDs and 32
reflections.

Body points in the hard frames are scored against the older human labels. Labelling was done by
Claude Code agents (`claude-fable-5-2`), about 3,000 to 6,000 tokens a frame. Agents do not
give identical answers twice, so the saved labels are the record, not the prompts.

## What we learned

**About the labels**
- The same name can mean different body parts. One labeller's `hindlimb` is the hip, another's is
  the paw. Measure where a point sits before merging names.
- A blank does not say why it is blank. For LEDs it mostly means out of sight (53 of 69, judged by
  Claude), if that recording normally labels the LED. Of the 886 we taught as hidden, 197 were red LEDs
  beside another labelled red LED, and in 143 more some light can be seen. Those are no longer taught.
- Models find wrong labels well: we listed the points that six of them, some of which never saw the rig or were
  stopped early, put elsewhere. All 22 frames with slips we already knew were on the list. Of the 577 strongest
  suspects 86 were wrong, in 81 frames. The others were hard to see or a matter of taste, so a person or Claude
  has to look at each one.
- Some recordings never label one LED, or have only one.
- 38 frames had red and green swapped. About 2% of `toby`'s LED labels sit on dark spots.
- Some rats were filmed at several zooms, and database camera scales can be wrong. We measure
  error in body lengths instead of centimetres.

**About the pictures**
- Confident mistakes of existing models are mostly LED reflections, orange cable taken for the red
  LED, and cables or track edges taken for the tail.
- On dim cameras the red LED is a dull glow on the end of the headstage, beside the orange cable.
  Claude missed it there at first.
- A second rat is rare, but one recording shows several in nearly every frame (`20211128_ch65_1`).
- Four rats have only head labels. A box guessed from the head is about three times the size of one
  drawn around the body.
- A box drawn around the labelled points leaves out the tail wherever nobody labelled its tip (79% of the rat
  finder's frames). The finder learns that, and the pose model never sees the tip. Hence `--tail-room`.

**About checking labels**
- People accept a plausible point that is already placed. Of 16 drafts that disagreed with an older
  label, 14 were accepted unchanged. So a checked draft is not independent evidence: label blind,
  compare, and show a person only the disagreements.
- "Remove point" often meant "not sure" instead of hidden: 40 of 54 removed body points were in view. Compare a
  removal with the scene without the rat (`compare_empty.py`) before saving it as hidden.
- Claude's confidence is useful: in the trial, nothing above 0.9 was wrong.
- The middle of the tail is hard to place by eye. Follow the tail from base to tip and take the halfway
  point (`place_tail_middle.py`), then look at the line that was followed.
- Do not draft ears that the headstage covers. The models place them from the shape of the head, and a
  person has to delete them.

**What made the model better, and what did not**

Usable at 5% wrong. The practice test is four rigs left out of training together with the validation rats. Two
seeds of one setting differ by up to 2 points, so smaller differences mean nothing without a second seed.

| Change | Effect |
| --- | --- |
| Varied heading, light, zoom and position (`--vary`) | practice test 68 to 80. It then needs all 30 epochs |
| Crop with room for the tail (`--tail-room`) | practice test 80 to 86, tail tip 19 to 71 |
| The same crop at 384 px | practice test 82, worse than 86 at 256 px |
| SuperAnimal or ImageNet start | validation rats: the same after 30 epochs, SuperAnimal sooner. Practice test: 68 and 71, so no gain (both without `--vary`) |
| About 80 hard frames of our own | hard frames, by models without that rat's hard frames: 94.4 to 95.7; ordinary frames no change |
| About 150 instead of 80 | hard frames 95.8: no further gain |
| Correcting labels | about 5 training frames in 1,000 had a real slip; validation rats 84.8 to 85.3, within chance |
| Median of eight models | 89.0 against 87.8 within 0.10 body length |
| Working out the tail's middle from base, tip and bend | left-out rigs 49 to 81 within 0.10 body length |

- Training frames are fitted almost perfectly, so the limit is new rats and places, not the size of the model.
- On the validation rats 79% of points are right in all of eight models and 5% in none. In left-out rigs 87% of
  the misses are points where the models are unsure or disagree: the pictures are hard, the labels are fine.
- People place hips, tail base and spine alike: for nearly every rat, rig and person the labels are within 0.03
  body lengths of where models that never saw them put the point (median). Exceptions: rs45's hips in the sleep
  box and sc144's tail base.

**About whole videos**
- Against each rat's own lab model, position (median 0.2 to 0.5 cm) and head direction (3 to 4 degrees) agree.
  On the tail base the rat's own model was better: of 30 disagreements judged blind, it was right in 20 and
  the shared model (`first`) in 3.
- Scores on labelled frames miss what matters there. Always track whole videos too and look at them.
- The rat finder judges each frame alone. It took equipment with blue lights, people and picture edges for
  the rat. Following one animal through the video (`boxes.py`) fixed the LED jumps: 94 frames to 0.
- Fewer jumps is not proof of better tracks. A first version jumped less because it stayed on the equipment,
  which never moves. Look at every place where a new version differs (`records/scripts/finder/view_paths.py`).
- In sc131 the tail base still jumps when the rat is curled up with its head beside its rear.
- A video cut with `ffmpeg -c copy` does not rewind to its first frame, so boxes and frames no longer match.
  Tracking opens the file anew and refuses a video whose frames are not as many as it says.

**About the tail**
- Nothing marks the middle, so the model finds the tail but slides along it. An arc through three right points
  is within 0.10 body length of the visible tail in 99% of frames, and 95% of strongly curved ones.
- Past a half circle the arc is of no use, and the model's own point is kept. Where that point lies beyond an
  end of the tail, the points contradict each other (none of 25 pictures showed such a tail), so the middle is
  left out.
- Where only the middle is unsure, the plain midpoint is right in 75% of frames, the model's point in 29%.
- The visible tail can be traced by computer between the three labels (90% of frames).

**About the sensors**
- The headstage gyroscope follows the turning of the LEDs (r 0.93 in four recordings). It needs care first: in
  rs45 and sc131 its channels hold accelerometer and gyroscope samples in turn, its scale is about 4 times too
  large, turning must be measured around gravity, and some frame times are wrong by 0.2 s.
- It is a second opinion, not the truth. Of 10 disagreements in whole videos, about 6 were right tracking with
  a tilted head and 3 were wrong LEDs.
- A reward port event is only a beam break: any part of the rat can cause it, it flickers, and it also happens
  in sleep epochs. In all 99 visits checked, a tracked point was within 30 px of the port.

**About code**
- Reviewing everything before the first long run paid off. It found labels that would have taught the
  rat finder the wrong thing, and folders that were skipped without a message.
- `glob` skips folders it may not open, and pandas `groupby` drops missing keys. Neither says so.
- One pick of frames or one seed misled us more than once. Repeat before choosing a setting.

**About DeepLabCut**
- By default, hidden points teach a two-step model nothing. Set `gradient_masking: false`.
- For a two-step model, `bbox_margin` and the pose model's `affine.scaling` do nothing: the crop follows the
  box. The rat finder undoes most of its own resizing. So neither part sees rats at varied sizes.
- Training cannot use mixed precision without patching it.
- If the rat finder is trained separately, it silently skips the SuperAnimal weights.
- Its two-thread inference, on by default, can lose entries. We use one thread (`use_one_thread`).
- Going on from a full snapshot also restores its last, tiny learning rate.
- DeepLabCut's own "best" snapshot ignores confident answers on hidden points. Choose with our scores.

## To look at

Before a release:
- [x] Choose a seed of `final_both`, then train on every split and score the test rats and rigs once.
- [x] Check the model trained on every split (`release`) on whole videos, and choose its rat finder.
- [ ] Ask for the hips to be added to Position V2's list of body parts. A person in the lab decides when.
- [ ] Decide where the weights live, and whether SuperAnimal's non-commercial licence is acceptable.
- [x] Try the whole path on a new rat with 0, 10 and 50 labelled frames.
- [ ] Update the public copy (`private/make_public.py`) and the labelling guide people read online.

Known weak points:
- [ ] Tail base of a curled-up rat, hips and spine in dark sleep boxes, and the tail tip of rs45.
- [ ] The rat finder still follows a person in a few frames, and misses a rat in plain view in others.
- [ ] In a rig it has not seen, the rat finder can prefer equipment in most frames
      ([below](#a-rig-the-model-has-not-seen)). Labelled frames fix it. Choosing between its boxes
      by what differs from the empty scene gains too little.
- [ ] The home box (55 training frames): tail base 33 to 44% for a new rat, and labelled frames did not help.
- [ ] A hidden green LED is sometimes placed on white fur or a reflection.
- [ ] `whiteLED`, `spine3`, `spine4` and `spine5` have no training labels, so ignore those outputs. Each paw
      has 13 to 21 training labels but about 800 to 1,200 outside training, mostly in frames we excluded.
- [ ] White-LED rats (9) are left out. Revisit if someone knows where that LED sits.

Open questions:
- [ ] Does the model invent a red LED for rats that only have a green one, such as `jacob`?
- [ ] Does treating blank LEDs as hidden help? Not compared.
- [ ] Pose batch 32 with a learning rate of 2e-4 is 2.3 times faster. Not compared on scores.
- [ ] Does the rat finder work for rats it never saw with a body label (`army`, `chimi`, `senor`,
      `wilbur`) and on the narrow linear-track camera? Those frames are left out of its training.
- [ ] Report `toby` with its label errors in mind, and `jacob` with a body length about 10% long. `toby`'s may
      be too long as well. The 159 test frames of `sc157` show only the head, so its body length comes from
      other rats in that rig.
- [ ] Define `head`, `back`, `redLED_L` and `redLED_R` with the people who labelled them.
- [ ] Later: test whether Spyglass can import a two-step model . If it
      cannot, import the finished poses instead.

## Adapting to one rat

Tried from `all296` on two validation rats, rs45 and sc142, always scored on their other videos: 10 or 50
frames, 500 or 2,000 steps, three learning rates, with or without known frames mixed in. Mean share
usable at 5% wrong over points and rigs:

- Without adapting 81% (rs45) and 88% (sc142). With the chosen settings and three random picks of frames:
  10 frames 92, 88, 88% and 90, 89, 83%; 50 frames 92, 93, 91% and 89, 89, 89%.
- Ten frames are not safe: one pick made sc142 worse than no adapting, mostly in the tail (tip 33%
  against 63 and 67% with the other picks). Every pick of 50 was better than none.
- The settings matter less than the frames. The longest, fastest training on 10 frames alone was
  the one that hurt (sc142 84%, mostly the tail). Mixing in known frames guards against that, but a person
  adapting the model does not have them.
- Gentler settings were then tried on three picks each. Mean and worst pick, in %:

  | frames, settings | rs45 (81 without) | sc142 (88 without) |
  | --- | --- | --- |
  | 10, 500 steps at 3e-5 | 89, 88 | 87, 83 |
  | 10, 200 steps at 1e-5 | 89, 88 | 88, 85 |
  | 20, 500 steps at 3e-5 | 92, 91 | 88, 86 |
  | 20, 200 steps at 1e-5 | 90, 89 | 89, 88 |
  | 20, 500 steps at 3e-5, half known frames | 91, 90 | 89, 88 |
  | 50, 500 steps at 3e-5 | 92, 91 | 89, 89 |
  | 50, 200 steps at 1e-5 | 90, 89 | 88, 87 |

- So `rat-pose adapt` keeps 500 steps at 3e-5 without known frames, about 2 minutes. The gentler settings are
  a little safer with 20 frames and worse with 50. Differences of 1 to 2 points are no more than between
  picks. Label 50 frames if you can, and keep the adapted version only if it is better on a video kept out.
- A model that looks at the empty scene adapts as well (`scene296`, same settings, three picks each;
  `records/scripts/adapting/with_scene.sh`). Mean and worst pick, in %:

  | frames | rs45, `all296` | rs45, `scene296` | sc142, `all296` | sc142, `scene296` |
  | --- | --- | --- | --- | --- |
  | 0 | 81 | 83 | 88 | 90 |
  | 10 | 89, 88 | 88, 86 | 87, 83 | 88, 84 |
  | 50 | 92, 91 | 92, 92 | 89, 89 | 89, 89 |

  The better the model is without adapting, the less there is to gain: for sc142 50 frames now lose a point
  (tail middle and tip 76 to 66%, tail base unchanged), while rs45 still gains 9.
- Not tested: whether an adapted version is worse for other rats.

## The test rats and rigs

`final_both` (seed 0, pose 30, finder 10 of `room`) was scored once on the rats and rigs kept apart
(`scripts/score_test.py`; `runs/shared/final_both/test`). Rates are at the confidence tracking counts as
found (0.5), with the 95% range over rats and videos. On the validation rats alone the final recipe was
not clearly ahead of the one before it (86.0 and 85.1 against 84.2 and 85.3 for the two seeds).

New rats in rigs the model knows (6 rats, 1,129 frames):

| | result | target |
| --- | --- | --- |
| rat found | 99.3% | |
| green LED usable | 99.1% (97.4 to 100) | 98% |
| red LED usable | 97.4% (92.0 to 100) | 98% |
| tail base usable | 86.1% (68.6 to 99.3) | 90% |
| wrong, all points | 0.7% (0.2 to 1.3) | under 1% |
| wrong LEDs in the hard frames, by kind | 0 to 4.3% | under 5% |

- Ears, spine and hips are usable in 96 to 100%, the nose in 90%, the tail tip in 70%, the tail middle in 47%
  (two rats).
- The tail base is 91 to 100% on the tracks, 59% in the sleep box and 33% in the home box (one rat, 39
  points).
- With labelled frames (`records/scripts/release/new_rats.sh`, three rats, pose only, three picks): mean
  usable at 5% wrong over rats, rigs and points 80.5 without frames, 80.4 with 10 and 82.9 with 50. The best lab
  model for each point reaches 59.7, and a model trained on the rat alone 46.3 with 10 frames and 62.0 with
  50. The shared model is ahead before any labelling, and 50 frames add little.

New rigs (12 rats, 7,178 frames): rat found 71.7%, usable at 5% wrong 38.9%.

| rig | rat found | green, red LED usable | tail base usable |
| --- | --- | --- | --- |
| hexmaze (1 rat) | 99.4% | 97.6, 97.0% | not labelled |
| maze (4 rats) | 89.0% | 93.2, 98.7% | 67.8% |
| fork-track (7 rats) | 55.9% | 54.1, 47.7% | 36.4% |

The ranges of a split with few rats mostly reflect their videos.

## A rig the model has not seen

What failed in fork-track is the rat finder. Its best box sits on a syringe pump or cables at the edge of the
frame in 44% of frames, often with a score above 0.9. Where the box holds the rat, the LEDs are right in 85 to
91% of frames; where it does not, in under 1%. The practice runs did not warn of this, because the rigs left
out there were rooms like the others. Fork-track shows the whole room, with equipment on the floor beside a
bright track. The rat is not smaller there: about 90 px from LEDs to tail base, as in the haight rigs (91 and
92), within the 68 to 200 px of the training rigs.

- Tracking whole recordings does not help (four recordings of two rats, `rig_videos.sh`,
  `rig_videos_score.py`): the rat is in the box in 39% of the labelled frames when tracked, against 46% when
  each frame is scored alone. The path through the video only counts against a place that keeps losing to a
  better box, and here the pump wins in most frames.
- A better choice between the finder's boxes gains little. The rat is among its five best boxes in 64 to
  98% of frames by rat (82% on average), so that is the most any choice can reach. Weighting each box's score
  by how much the picture inside it differs from the video's empty scene finds the rat in 63% of fork-track
  frames against 56%, and loses 0.4 to 0.6 points in rigs the finder knows (`box_choice.py`). Taking the box
  that differs most reaches 73% there but drops the validation rats from 99.9 to 88%. Not adopted.
- Teaching the finder labelled frames of the rig does help. Frames from a rat's first two fork-track videos,
  pose (500 steps) and finder (300 steps) both continued at 3e-5, scored on the rat's other videos
  (`new_rig.sh`). Rat found; usable at 5% wrong over all points:

  | rat | 0 frames | 10 frames | 50 frames |
  | --- | --- | --- | --- |
  | aro | 39.6; 29.6 | 97.5; 97.9 | 99.2; 98.7 |
  | james | 16.0; 9.2 | 99.5; 93.1 | 100; 95.1 |
  | peter | 49.4; 38.0 | 98.6; 87.0 | 99.6; 95.7 |
  | caius | 56.0; 49.0 | 98.0; 97.4 | 99.3; 98.7 |
  | embry | 82.7; 67.0 | 97.7; 89.8 | 98.7; 92.8 |
  | marcus | 50.5; 29.5 | 89.0; 82.2 | 94.5; 90.1 |
  | quil | 81.7; 49.9 | 98.0; 87.9 | 100; 90.0 |

  With 50 frames the LEDs are usable in 91 to 100% and the tail base in 85 to 98%.
- Frames of one rat help the others in the rig: after 50 frames of aro, the finder alone found the rig's other
  six rats in 98.7% of 300 frames, against 61.8%.
- The finder alone is not enough. With the pose model unchanged, james had 64% of points usable after 10
  frames and peter 72%, against 93 and 87% with both taught.
- In rigs the finder knows it does no harm (`known_rig.sh`, validation rats, pose alone against pose and
  finder, all points): rs45 90.4 and 90.8 with 10 frames, 92.8 and 93.7 with 50; sc142 91.2 and 91.9, 88.7 and
  90.3. So `rat-pose adapt` teaches both parts unless `--keep-finder` is given.
- These tests were designed after the test scores were seen, on a rig of the test set, with settings
  taken from the first trial on one rat. They show that the fix works there, not how well it works on
  another new rig.

## The released weights

`release` is the final recipe trained on every split (27,429 frames, 56 rats): pose 30 epochs in 465 min,
finder 10 epochs in 261 min. It was checked on whole recordings (`check_videos.sh`, `compare_finders.py`,
`score_tracks.py`, `first_run/check_tracks.py`), with the scored model `final_both` beside it.

| | `final_both`, finder `room` | `release`, finder `room` | `release`, its own finder |
| --- | --- | --- | --- |
| Validation videos (4; 164,725 frames): both LEDs found, by video | 93.1 to 99.1% | 93.5 to 99.0% | 93.2 to 99.0% |
| Frames with a jump; LEDs too far apart; sides swapped | 441; 97; 18 | 474; 44; 17 | 441; 58; 10 |
| Fork-track recordings (4; 117,742 frames): both LEDs found | 8 to 95% | 18 to 96% | 73 to 98% |
| Fork-track labelled frames (180): rat in the box; all points usable | 39.4%; 34.5% | 39.4%; 45.2% | 100%; 99.6% |

- The two finders agree in rigs both know: where both find the LEDs they are under 8 px apart in the validation videos (median 0.2 to 0.4), and
  each finds them in 0.1 to 0.4% of frames where the other does not.
- `release` learned from the fork-track frames, so the last row only shows that it learned the rig. With the
  finder `room` it is as stuck on the pump as `final_both`: a pose model cannot repair a wrong box.
- So `shared-1` is pose 30 and finder 10 of `release`. A rig that neither has seen is still expected to
  behave as fork-track did for `room`.
- In the fork-track frames `release` is confident about an LED in 8 of 360 cases where the label is blank.
  Blank LEDs are trained as "not there", which may be wrong for some of these labels.
- The real command (`rat-pose track runs/models/shared-1` on a 60 s clip of sc131) ran without error.

## Choosing the final recipe

Five changes were tried on top of `practice_vary_room` with our 296 frames (`practice_base296`), each with
two seeds and four rigs left out of training. Share of all 24,134 practice points usable at 5% wrong, and the gain
with its 95% range over videos (`records/scripts/guide/compare.py`). The rule, written before the results:
keep a change that gains 2 points or more and does not make the left-out rigs worse.

| Change | Two seeds, % (base 86.6, 87.0) | Gain | Left-out rigs | Kept |
| --- | --- | --- | --- | --- |
| Two more points traced along the tail | 87.4, 86.8 | 0.3 (-0.4 to 1.0) | | no |
| 60 epochs instead of 30 | 86.9, 87.8 | 0.6 (-0.8 to 1.6) | 0.5 | no |
| Mirrored images (`--mirror`) | 88.5, 87.6 | 1.2 (0.2 to 2.4) | 1.3 | not alone |
| Empty scene (`--scene`) | 87.8, 87.8 | 1.0 (0.2 to 1.6) | 1.5 | not alone |
| Mirrored images and empty scene | 88.7, 88.9 | 2.0 (0.7 to 3.5) | 2.0 (1.4 to 2.9) | yes |

- The two kept changes help different points: mirroring the ears and nose, the empty scene the tail (base 2.4,
  middle 3.7, tip 3.0 points together). The LEDs stay at about 99%. The upper spine loses 2 points.
- In whole videos the empty scene alone already cut frames with an impossible pose by about a quarter (four
  videos, 164,725 frames; 867 and 718 without, 563 and 576 with), most of them in one sleep-box video.
- The gain only just meets the rule, and it is the best of five tries against the same two base runs, so part
  of it can be luck. The test rats and rigs were not used for any of this.
- The rat finder needs no longer training: its epoch 8 is as good as epoch 10.
- The corrected labels (`data-final`) changed scores little: 0.5 points (-0.7 to 1.5) on the validation rats,
  tail base 2.6. They are used because they are more right, not because they score better.

## Showing the empty scene

`rat_pose.scene` gives the pose model a fourth channel: how much each pixel differs from the typical
picture of the video (`train_shared.py --scene`, after `add_scene.py`). The final recipe uses it.

- The light changes within 10 of 564 videos, so each state of the light gets its own typical picture.
  A frame in a light that was seen fewer than 5 times gets an all-zero channel, which means unknown. Training
  also blanks a tenth of the pictures so that the model can do without.
- A rat that often sits in one place is in the "empty" scene too, and leaves a ghost when it is elsewhere.
- Projects may have cropped their frames, so scenes of one recording can differ in size.
