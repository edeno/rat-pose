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
| 16. Train on every rat and rig, and check on whole recordings | `records/scripts/release/train.sh`, `check_videos.sh`, `save_model.py` | `shared-1`: [model card](model-card-shared-1.md) |
| 17. Settle the points, label hips anew, add ring lights, bent rats and hard boxes | [standard-points](standard-points.md), `records/scripts/rig_bodies/` | dataset `data-next` |
| 18. Score 13 rats nobody had trained on | `release/pick_final.py`, `pick_final_frames.py`, `rig_bodies/score_held.py final` | `shared-2`: [model card](model-card.md), [below](#thirteen-rats-no-version-had-seen) |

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
- For a two-step model the pose model's `affine.scaling` does nothing: the crop follows the box.
  `bbox_margin` does nothing for us either, because we supply our own boxes; in an ordinary DeepLabCut
  project it sets the boxes. The rat finder undoes most of its own resizing. So neither part sees rats at varied sizes.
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
- [x] Update the public copy (`private/make_public.py`): done 2026-12-18 with `shared-1`, 2026-12-25 with `shared-2`.
- [x] Update the labelling guide people read online: done 2026-12-24, same text as [labelling-guide.md](labelling-guide.md).

From the independent review of 2026-12-19 against DeepLabCut's advice (the full list is in the log):
- [ ] The rat finder had the least care: 10 epochs (their default is 250), default image variation, and a
      version chosen on rats where every version finds the rat in 99.8 to 99.9% of frames. Choose its
      settings on the rigs left out in turn.
- [x] Score the points, not only the finder, in rigs the model has not seen:
      [thirteen new rats, four new rigs](#thirteen-rats-no-version-had-seen).
- [ ] Conditional top-down models, DeepLabCut's own answer to a finder that loses the animal, were never
      looked at.
- [ ] 71% of training frames come from two rigs, and sampling is balanced by rat, not by rig.
- [ ] Read SuperAnimal's full licence terms before deciding; the review reports more than "no commercial
      use" (academic use only, a citation asked for). Starting from it showed no gain beyond speed.

Known weak points:
- [ ] Tail base of a curled-up rat, hips and spine in dark sleep boxes, and the tail tip of rs45.
- [ ] The rat finder still follows a person in a few frames, and misses a rat in plain view in others.
- [ ] In a rig it has not seen, the rat finder can prefer equipment in most frames
      ([below](#a-rig-the-model-has-not-seen)). Labelled frames fix it, and in the one rig tried the
      finder can teach itself from frames the pose model confirms, in both rigs tried
      (`rat-pose adapt --tracked`). To do: try it in the next rig that is really new. Choosing between its boxes by what differs from the empty
      scene gains too little.
- [ ] The home box (55 training frames then, 174 for `shared-2`): tail base 33 to 44% for a new rat, and labelled frames did not help.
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
- The finder can also teach itself the rig, without labels (`self_taught.py`). DeepLabCut's "video
  adaptation" retrains on the model's own output (boxes above 0.9 and points above 0.1 by default); a
  finder that is sure of a pump would teach itself the pump, so a frame only counts where the pose model confirms the rat: both LEDs at 0.9 or more,
  the tail base found, the LEDs a usual distance apart. Fifty such frames from the tracks of a rat's first two
  recordings, the box drawn around the model's points, 300 steps as above. Scored on the rat's other videos;
  rat found, and usable at 5% wrong over all points:

  | rat | confirmed frames | finder taught itself | pose as well | 50 labelled frames |
  | --- | --- | --- | --- | --- |
  | aro | 2 and 5% | 95.8; 84.8 | 95.8; 90.6 | 99.2; 98.7 |
  | james | 3 and 2% | 98.0; 69.1 | 98.0; 85.0 | 100; 95.1 |
  | peter | 6 and 9% | 97.1; 79.1 | 96.7; 79.8 | 99.6; 95.7 |
  | caius | 12 and 85% | 98.0; 87.5 | 98.0; 90.6 | 99.3; 98.7 |
  | embry | 67 and 46% | 94.3; 82.4 | 94.3; 86.8 | 98.7; 92.8 |
  | marcus | 0 and 37% | 93.0; 63.8 | 93.5; 74.3 | 94.5; 90.1 |
  | quil | 52 and 52% | 98.4; 62.1 | 98.4; 64.8 | 100; 90.0 |

  - The rat is found in 93 to 98% of frames, against 16 to 83% before and 94.5 to 100% with 50 labelled
    frames. A few confirmed frames in a hundred are enough. The rig's other rats are found in 80 to 98%
    (51 to 66% before), and the validation rats as before (99.8 to 99.9%).
  - The points stay behind labelled frames. Continuing the pose model on its own output (500 steps) adds 1 to
    16 points for the rat and costs the validation rats: tail base 76 to 84% against 87 to 89%, all points
    up to 4 lower. Quil's tail base stays at 50%, against 97% with labelled frames.
  - A second rig and a rat with one LED: jacob in the maze, with a rule that needs one confident LED at a
    usual distance from a confident tail base. Rat found 91.4% against 60.4% before; usable at 5% wrong 76.6
    against 43.6; the maze's other rats 99.7 against 99.1. The same rule on six fork-track rats does as well as
    the two-LED rule (rat found 93 to 99%, the rig's other rats 87 to 98%). The validation rats are found in
    99.1 to 99.9% with it, against 99.8 to 99.9, so it may cost known rigs half a point.
  - So for a new rig: let the finder teach itself first, then label frames if the points are not good enough.
    `rat-pose adapt MODEL --tracked RESULTS/*_summary.json` does it, with the one-LED rule, from the tracks
    that `rat-pose track` wrote, and leaves the pose model alone. Run on aro's two recordings it gave the
    trial's result within two points (rat found 94.2% against 93.3). Both rigs were tried after their test
    scores were seen, with one pick of frames, and from the scored model `final_both`, not from `shared-1`,
    which has learned these rigs.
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

### Each rig left out in turn

How often would the released finder find the rat in a rig it has never seen? One finder was trained for each
rig with that rig's frames taken out of every split (`records/scripts/release/leave_rig_out.sh`, 10 epochs,
otherwise as the release), and scored on the frames taken out (`runs/leave_rig_out/*/found.csv`; rat found,
mean over rats). "All rigs" is the released finder on the same frames, which it trained on, so it is the most
that can be expected. The six smallest rigs were left out together.

| Rig left out | Frames | Rats | All rigs | Left out | Worst rat, left out |
| --- | --- | --- | --- | --- | --- |
| fork-maze | 8,331 | 17 | 100.0 | 99.9 | 99.2 |
| hexmaze | 2,450 | 1 | 99.9 | 99.3 | 99.3 |
| fork-track | 2,588 | 7 | 100.0 | 96.9 and 97.8 (two seeds) | 92.8 and 95.0 |
| maze | 2,140 | 4 | 100.0 | 97.2 | 90.0 |
| sleep-box | 5,405 | 29 | 100.0 | 97.0 | 77.6 |
| y-maze | 334 | 1 | 100.0 | 100.0 | 100.0 |
| open-field | 80 | 1 | 100.0 | 100.0 | 100.0 |
| saleft | 106 | 1 | 100.0 | 99.1 | 99.1 |
| saright | 97 | 1 | 100.0 | 97.9 | 97.9 |
| home-box | 155 | 3 | 100.0 | 94.9 | 86.7 |
| linear-track | 283 | 2 | 80.6 | 74.0 | 72.0 |

- A rig the finder has not seen costs it 0 to 5 points, where the test on fork-track had cost 44. The
  difference is what else it trained on: the scored model's finder (`room`) knew none of fork-track, maze and
  hexmaze, the three rigs that show a whole room; with any two of them in training the third is found in 97%
  of frames or more (96.9% in one of the fork-track runs). So the test-set figure for a new rig was pessimistic for the released model, which has
  all three.
- The hardest cases are not the new rooms. The sleep box without its own frames loses one rat in four
  frames (77.6%), and the linear track is found in only 81% of frames even by the finder that trained on it
  (62% for one of its two rats): 283 frames from a narrow camera view. That rig needs a look of its own.
- One seed each, except fork-track. Fork-track, maze and hexmaze were test rigs whose scores had been seen, so
  this is a look after the fact, and it measures the finder only, not the points.

The points behind those finders (`records/scripts/release/rig_points.py`, `runs/rig_points/*/scores.csv`;
2026-12-19). The pose model is the scored one (`final_both`), which trained on none of the three rigs; only
the finder changes. Usable at 5% wrong, each rig with its own threshold, and the rat found:

| Rig | Finder that knew none of the three (`room`) | Finder that knew the other two | Finder that trained on the rig (`release`) |
| --- | --- | --- | --- |
| fork-track | 38.3 usable, found 55.9 | 77.0, found 96.9 | 78.5, found 100.0 |
| maze | 83.4, found 92.6 | 88.5, found 97.2 | 90.6, found 100.0 |
| hexmaze | 50.0, found 99.4 | 50.8, found 99.3 | 50.9, found 99.9 |

- Nearly all of what the fork track lost was the finder. With a finder that has seen two other whole-room
  rigs, a pose model that has never seen the fork track gives 77% usable there, 1.5 points under the most
  the finder can give.
- The hex maze is not a finder problem, and its 50% is not the rig either: see "The same scores point by
  point" below. Both lights are usable in 98 to 99% of frames; the two forelimb points fail.
- Still one seed, after the fact, and the pose model here saw none of the three rigs, while the released
  one saw all of them.

### The same scores point by point

The overall figure is a mean over the points labelled in a rig, so it hides which point fails
(`records/scripts/release/rig_points_by_point.py`, `runs/rig_points/by_point.csv`; 2026-12-19). Usable at
5% wrong for each point alone, scored pose model `final_both`:

| Rig, finder | Green LED | Red LED | Tail base | Back | Head | Nose | Left, right forelimb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fork-track, `room` | 54.4 | 49.1 | 38.4 | 40.6 | 31.2 | 13.6 | |
| fork-track, knew the other two | 90.0 | 89.2 | 80.4 | 79.5 | 57.2 | 47.6 | |
| fork-track, `release` | 90.1 | 90.6 | 82.1 | 81.5 | 58.8 | 53.9 | |
| maze, `room` | 93.2 | 98.7 | 75.3 | 66.0 | 83.8 | | |
| maze, knew the other two | 98.3 | 99.1 | 84.6 | 70.3 | 90.5 | | |
| maze, `release` | 100.0 | 99.6 | 89.2 | 71.2 | 93.0 | | |
| hexmaze, `room` | 98.4 | 98.8 | | | | | 2.7, 1.3 |
| hexmaze, knew the other two | 98.6 | 98.6 | | | | | 2.7, 2.3 |
| hexmaze, `release` | 98.9 | 99.2 | | | | | 4.3, 1.3 |

- The hex maze's 50% is two points at 98 to 99% and two at 1 to 4%. The lights there were never the
  problem, and no finder changes the forelimbs. The scored model trained on 20 left and 17 right forelimb
  labels (the other 250 or so outside the hex maze are in excluded frames). Its misses are not scattered:
  three quarters lie 0.10 to 0.25 body lengths from the label, toward the lights, and with that one shift
  removed about 80% are within a tenth (`records/reviews/2026-12-19-evidence-inference.md`). So either the
  model learned a slightly different spot from 20 labels, or the hex-maze project marks another place
  than the others. Not settled; nobody has looked at the frames side by side.
- Earlier text here, and what was said on 2026-12-18 and 19, called the hex maze "the pose model in a rig
  it has not seen". That was read off the mean without looking at its parts, and it was wrong.
- In the fork track the weak points behind a good finder are the head (57 to 59) and the nose (48 to 54);
  in the maze the back (70 to 71). Lights are 89 to 100 and the tail base 80 to 89.

### How much of the error is the labels marking another spot

For each point in a rig the model has not seen: its median offset from the label along the body and across
it, for the rig and for each rat (`records/scripts/release/point_shift.py`, stored predictions). Then where
people put each label along the rat, from the labels alone (`label_places.py`; 0 at the middle of the
lights, 1 at the tail base), and the frames looked at (`label_sheet.py`, `runs/label_places/*.png`). All
after the fact, 2026-12-19. Share within a tenth of a body length, no confidence threshold:

- `head` means two things. Each rat has its own label project. Most put `head` on the headstage between the
  two lights (median place 0.00 for 14 of 17 rat and rig groups). The fork-track projects of marcus, peter
  and quil put it in front of the headstage, on the snout (-0.18, -0.17, -0.13; 62 to 88% of their frames),
  and so do 17 to 42% of the sleep-box frames of marcus, aro and peter, which are training frames. A fifth
  of all 6,597 `head` labels are of the second kind. The model answers with the first, so `head` scores 54%
  in the fork track; with each rat's offset removed, 74 to 78%.
- The hex maze's `forelimbL` and `forelimbR` are not paws. In the brightened frames they sit at the front
  ends of the two white flanks, the shoulders, in every one of the 299 frames. The 37 forelimb labels the
  scored model trained on mark a paw where one shows beside the body. So its hex-maze "forelimbs" are
  0.15 to 0.18 off, and 62 to 71% are within a tenth once that is removed, against 9 and 4%. The released
  model trained on the 299 as forelimbs, against about 26 real ones, which is why it reports forelimbs
  confidently in the fork track (98 and 87% of frames) where the scored model does not (9 and 20%).
- `back` is a loose point: its median place runs from 0.17 to 0.40 by rat on the fork track, 0.33 to 0.39 in
  the maze, 0.27 to 0.48 in the sleep box, with half the labels of one rat spread over 0.1 to 0.3.
- Hips are consistent: 0.54 to 0.67 along and 0.09 to 0.31 to the side in all 33 groups, and the labels two
  Claude labellers agree on in the fork track and maze sit at 0.61 to 0.63 and 0.16 to 0.21.
- No other scored point has an offset over 0.05. Fork track: lights 90 to 91%, tail base 81, back 81, nose
  69. Maze: lights 98 to 99, head 90, tail base 84, back 69.
- So in a new rig, given the right box, the lights carry over; `head` and the hex-maze forelimbs score low
  because the name covers two spots. Not decided: what to do with `head`, and with the hex-maze pair.

### Pose models with one rig left out

The released recipe, trained on every frame except one rig's (`leave_rig_out_pose.sh`; 30 epochs, 483 to
500 minutes, no errors), behind the finder trained without the same rig. Scored only in the left-out rig:
the model trained on the held-out frames of every other room, so those are not tests. Usable at 5% wrong,
beside `final_both` behind the same finder:

| Left-out rig | All points | Green LED | Red LED | Tail base | Other points |
| --- | --- | --- | --- | --- | --- |
| fork-track, `final_both` | 77.0 | 90.0 | 89.2 | 80.4 | back 79.5, head 57.2, nose 47.6 |
| fork-track, `without_fork-track` | 81.3 | 95.0 | 95.3 | 87.1 | back 80.4, head 59.3, nose 70.2 |
| maze, `final_both` | 88.5 | 98.3 | 99.1 | 84.6 | back 70.3, head 90.5 |
| maze, `without_maze` | 89.7 | 98.3 | 99.8 | 89.1 | back 72.9, head 88.5 |
| hexmaze, `final_both` | 50.8 | 98.6 | 98.6 | | forelimbs 2.7, 2.3 |
| hexmaze, `without_hexmaze` | 50.2 | 98.7 | 98.8 | | forelimbs 1.3, 0.7 |

- The two models have the same settings (`run.json`) and differ only in training frames: the new one adds
  the validation and new-animal frames and the other two whole-room rigs, a third more entries.
- None of these differences is a finding. Two seeds of `final_both` differ by 3.9 points overall on 600
  fork-track frames, by 31 on the nose and 5 on the tail base (same review), so 81.3 against 77.0 is one
  seed apart. Only the lights (95 from 90) lean beyond that. The nose's 70 from 48 is mostly the
  threshold the measure picks: with no threshold it is right in 68 to 70% for both.
- Maze: tail base 89 from 85, the rest within 3 points either way. Same caution.
- Hex maze: nothing to gain in the lights, nothing gained in the forelimbs.

### Hips fade in the fork track, the maze and the same rats' sleep-box frames

Three sets of frames share one labelling scheme (lights, head, back, tail base, never hips), one group of
rats (11 with fork-track or maze frames) and one lab's cameras: the fork track, the maze, and those rats'
sleep-box frames, 7,343 frames. In them the hip output loses height and accuracy as training goes on
(`records/scripts/release/point_confidence.py`, `hip_targets.py`; `runs/hip_confidence/`; 2026-12-19;
reviewed the same day, `records/reviews/2026-12-19-evidence-{numbers,inference,mechanism}.md`).
Share of 600 frames with the left and the right hip at 0.5 or more:

| Frames | Model | Epoch 6 | 12 | 18 | 24 | 30 |
| --- | --- | --- | --- | --- | --- | --- |
| maze | `final_both`, trained on neither rig | 99, 99 | 99, 100 | 99, 99 | 98, 99 | 98, 98 |
| maze | `without_maze`, trained on the fork track | 99, 94 | 89, 88 | 89, 92 | 60, 71 | 64, 70 |
| maze | `release`, trained on the maze | 99, 97 | 92, 92 | 44, 45 | 75, 70 | 37, 30 |
| fork-track | `without_fork-track`, trained on the maze | 98, 97 | | 81, 72 | 54, 36 | 56, 34 |
| fork-track | `release` | 98, 94 | | | | 53, 54 |
| sleep box, back and no hips labelled | `final_both`, trained on these frames | 92, 92 | 87, 83 | 82, 85 | 73, 68 | 71, 73 |
| sleep box, back and no hips labelled | `release` | 86, 80 | 92, 90 | | | 39, 52 |
| sleep box, hips labelled | `final_both`, `release` | | | | | 98 to 99, 96 to 98 |
| hexmaze | `final_both`, `release` | | | | | 96 to 97, 98 to 99 |

- Read the table with the medians: 0.5 cuts through the middle of the distribution. Median hip confidence of
  `release` in the maze is 0.75, 0.71, 0.48, 0.60, 0.44 at epochs 6 to 30 (share at 0.3 or more: 100, 100,
  83, 97, 78); `without_maze` goes from 0.81 to 0.60; `final_both` stays at 0.83 to 0.86, its second seed
  0.79. The "confidence" is the clipped height of a regressed heatmap peak, not a probability.
- The fall within each run from epoch 6 is solid. The ordering between runs is not: the scored model's two
  seeds are 14 to 22 points apart on this share (maze 98 and 82 to 84; fork track 94 and 72 to 76), as far
  as `without_maze` is from either. Only `release` in the maze is clearly outside that. So "more frames,
  more loss" and "carries to a rig it never saw" are not shown.
- It is uneven over rats. `release` on the fork track, left hip at 0.5 or more by rat: 8, 11, 11, 64, 75,
  87, 88%. Three rats lost their hips, four kept most. The scored model is at 90 to 98 for all seven.
- Position falls too. Against the labels two Claude labellers agree on (92 hips in fork track and maze),
  `release` is right in 79 at epoch 6 and 60 at epoch 30 (21 lost, 2 gained); the models with a rig left
  out in 71 and 61. At epoch 30 an unsure hip is right about as often as a sure one, so the confidence does
  not sort good hips from bad there. Where `release` is under 0.5 its hip still lies within a tenth of a
  body length of the scored model's in 79 and 86% of maze frames, 55 and 68% in the fork track.
- Epoch 6 of `release` scores best on those labels (79 of 92; `final_both` 71), but it trained on those
  frames. With the rig left out, epoch 6 gives 71 against 70 for `final_both`: no early advantage in a rig
  the model has not seen. The fork-track counts sit on the edge of the tenth-of-a-body criterion (every
  model's hips are 0.05 to 0.08 headward of the labels), and the labels come from 5 rats.
- It is NOT a general rule that a point without labels fades. The same models train on other frames whose
  labels lack hips and keep the hips there: haight-left and haight-right (median 0.91 and 0.93, 96 and 100%
  at 0.5 or more), sleep-box frames with neither back nor hip labels (0.82, 92%), and the hex maze, where `release` rises
  from 0.81 to 0.89 over training on 2,450 frames with no body label at all. Three quarters of all training
  entries lack hip labels. And of the unlabelled points in the affected frames only the hips fall: ears,
  nose, tail tip and hood base hold or rise.
- Training is not told "no hips". The hips of these frames reach the loss marked as ignored and get zero
  weight and zero gradient (300 of 300 draws here; 1,500 of 1,500 and a gradient check in the review). No
  other part of our code touches them: the LED rules make LED rows only, mirroring pairs are right,
  repeats and boxes do not change flags, batch-norm is frozen, and weight decay is too small and not
  specific. So the cause is indirect and not known. What the affected frames share that the spared ones
  lack is that other BODY points are supervised there (back, head, tail base) while hips never are; `back`
  and a hip are never labelled in the same frame anywhere. Rats, cameras and scheme cannot be told apart
  with the data we have.
- It is the shared features that changed, not the hip output layer (`hip_readout_swap.py`, `release`, 600
  frames each). The layer's hip rows kept their direction from epoch 6 to 30 (cosine 0.96 and 0.94) and
  grew, like every other point's. Read with either epoch's hip rows, the epoch-30 features of maze frames
  give about half the hip height that hex-maze or hip-labelled sleep-box frames give (medians 0.26 against
  0.54 with the epoch-6 rows, 0.44 against 0.88 with the epoch-30 rows); at epoch 6 the maze was at 0.75,
  the hex maze at 0.76 to 0.81. So what the backbone computes for these frames stopped carrying the hips.
- DeepLabCut's "memory replay" (`modelzoo/memory_replay.py`) fills points a project lacks with the starting
  model's answers. It is only for fine-tuning ONE project from SuperAnimal with SuperAnimal's output layer
  kept (`core/weight_init.py` refuses it otherwise); our output layer starts fresh, so there is nothing of
  SuperAnimal's to forget, and for pooling projects the library itself only masks, as we do. So it is a
  related idea, not the library's answer to this.
- For use: in these two rigs the released model's hips are unreliable in some rats, and their confidence
  does not tell which. Other unlabelled points there are unchecked (it gives forelimbs at 0.5 or more in 98
  and 87% of fork-track frames, the scored model in 9 and 20).

### Training only the standard set of points

`--standard` leaves `head`, `back`, `hoodBase` and the hex maze's shoulder labels untaught
(`docs/standard-points.md`). Two seeds of `without_fork-track` trained that way, scored on the fork track
beside the run that taught them all (`records/scripts/release/standard_test.py`; 2026-12-19; the readings
were written in the log before the runs ended). Epochs 6, 12, 18, 24, 30:

| | all labels taught | standard set, seed 0 | standard set, seed 1 |
| --- | --- | --- | --- |
| hip confidence, median | 0.79, 0.76, 0.59, 0.48, 0.49 | 0.71, 0.83, 0.90, 0.69, 0.80 | 0.77, 0.78, 0.36, 0.72, 0.65 |
| rats of 7 with hips at 0.5 or more in under half their frames, epoch 30 | 5 | 0 | 0 |
| hips within a tenth of the 45 agreed labels, epoch 30 | 23 | 24 | 25 |
| lights, tail base and nose usable at 5% wrong, epoch 30 | 86.9 | 87.2 | 86.9 |

- No cost on the points both teach: none is more than 4 points lower in both seeds (green light 4.3 lower in
  seed 0 only, at confidence 0.5).
- The hips are not settled by it. By the readings fixed beforehand the result is undecided: seed 0's hip
  confidence ends above where it started, seed 1's ends 0.12 below (limit 0.1), and at epoch 18 seed 1 had
  lost the hips in all seven rats before getting them back by epoch 24. Positions are no better (24 and 25 of
  45 against 23).
- In the maze and sleep-box frames it trains on, the standard set ends at 0.63 and 0.55, and 0.62 and 0.49,
  against 0.50 and 0.56: little difference.
- Confidence moved between the body points nobody labels there: hips up, `spine1` and `spine2` down (0.48 to
  0.60 against 0.81 to 0.85). The earlier remark that the lower spine "stays" in these frames was the
  taught `back` point holding it.
- So an unlabelled body point in these frames is not held by anything, with either label set, and one
  snapshot can differ from the next by as much as the whole fall seen in one run. The remedy that does not
  depend on that is to label the point there.

### More variation in the finder's training

Two finders trained as the scored one was (`room`: training rats only, none of the three test rigs), 10
epochs, on `data-final`, two seeds each (`records/scripts/release/finder_settings.sh`; 2026-12-19): one with
DeepLabCut's own variation (`finder_base`), one with ours added (`--vary`: quarter turns, brightness,
contrast and size; `finder_vary`). The pose model is the scored one behind each. Rat found, the two seeds:

| Rig | `room` | Plain | With variation |
| --- | --- | --- | --- |
| fork-track | 55.9 | 75.8 and 68.5 | 91.1 and 84.7 |
| maze | 92.6 | 93.9 and 94.1 | 95.8 and 95.7 |
| hexmaze | 99.4 | 98.9 and 98.6 | 99.8 and 99.7 |

Usable at 5% wrong: fork-track 53.3 and 48.5 plain, 64.3 and 62.0 with variation; maze 84.8 and 85.8,
86.2 and 86.7; hexmaze 50.6 and 50.5, 50.0 and 50.8.

- Variation helps a finder in a rig it has not seen: on the fork track both seeds with it are above both
  without, by 16 points of rat found on average where the seeds of one setting differ by 7. The worst rat
  there goes from 50 and 36% found to 81 and 76%. The maze gains 2 points; the hex maze, already found, does
  not move, and its points stay at 50% (the pose model, as above).
- It costs nothing where the finder trained: on the new-animal test frames in the fork maze, both haight
  rooms and the sleep box the rat is found in 100% of frames with every finder; the home box (50 frames)
  varies between runs (98 and 84 plain, 98 and 96 with variation).
- `room` is below both plain seeds on the fork track (55.9 against 75.8 and 68.5). `room` trained on the
  earlier dataset, 296 training frames fewer (none from the test rigs), and is one run, so the added frames
  and the spread between runs cannot be told apart.
- More rigs still helps more than variation: the finder that knew the other two test rigs finds the rat
  on the fork track in 96.9% of frames.
- After the fact, as every figure for these rigs is. The released finder was trained without `--vary`.

### Thirty epochs against ten

The same two finders trained for 30 epochs, not 10, scored at their saved epochs (2026-12-19; `final_both`
behind each). Rat found on the fork track:

| Finder | 10-epoch runs, two seeds | 30-epoch run at epoch 6 | 12 | 18 | 24 | 30 |
| --- | --- | --- | --- | --- | --- | --- |
| plain | 75.8, 68.5 | 62.5 | 66.3 | 68.9 | 70.3 | 70.4 |
| with variation | 91.1, 84.7 | 92.1 | 72.9 | 72.2 | 69.0 | 67.4 |

- With variation, the one 30-epoch run finds the fork-track rat about 20 points less often from epoch 12 on
  than at epoch 6 or in either 10-epoch run. The fall is over the whole rig (all 7 rats, 39 of 51 videos by
  more than 10 points, none rising) and happens between epochs 6 and 12 at a constant learning rate, with
  the same training loss as the 10-epoch run, so it is not a matter of fitting harder. It is one run:
  whether 30 epochs reliably lose it needs a second seed. The maze (95.6 found at 30, 98.4 at 6) and the
  known rooms (96 to 100) hardly move.
- Variation still helps at 30 epochs once oversized boxes are set aside: a quarter of the plain finder's
  boxes there are oversized against 6% with variation, and in normal-sized boxes the rat is found in 65
  against 53% (review). What stands on two seeds is the 10-epoch gain.
- The pose model's labelled points in a rig left out, usable at 5% wrong at epochs 6, 18, 24, 30: fork
  track 82.3, 80.9, 79.7, 81.3; maze 89.4, 89.6, 89.2, 89.7. That measure picks its own threshold (0.0 to
  0.4 here). At a fixed 0.5 the fork track gives 71.0, 74.8, 75.3, 77.5, all of the rise from the nose, and
  the maze 86.5 to 88.2. So positions are as good at epoch 6; confidence in them still grows.
- Stopping the pose model earlier is not established as a remedy for the hips. On the three validation
  rats `final_both` gives 80.8, 85.5, 85.6, 86.4, 86.3 at epochs 6 to 30; epoch 12 against 30 is -1.1
  (95% -3.5 to +0.9), with tail tip 56 against 64 and nose 57 against 64. That is another model than the
  released one, which takes half as many steps again per epoch. And in the maze the released model's hip
  positions are already at their epoch-30 level by epoch 12 (38 of 47 right, 45 at epoch 6).
- One seed of each 30-epoch run; every figure after the fact, and any epoch chosen from these would be
  chosen on the test rigs.

### Body points in the three test rigs

Nobody labelled hips or tail tips in the fork track, maze or hex maze, so the model's body points there had no
score. Two blind Claude labellers placed the two lights, tail base, tail tip and both hips on 80 frames held
out for scoring (`records/scripts/rig_bodies`; 20 pilot frames and 60 of `round-01`; three fork-track rats,
two maze rats, three of the hex-maze rat's days). A label counts where both placed the point within a tenth
of a body length of each other, taken at the middle of the two.

| Point | Both placed, of 80 | Of those, within a tenth | Within a tenth of people's label |
| --- | --- | --- | --- |
| Lights | 158 of 160 | 158 | 158 of 159 and 159 of 159 |
| Tail base | 69 | 63 | fork track and maze: 48 of 50 for each labeller |
| Left hip, right hip | 70, 72 | 68, 68 | not labelled by people |
| Tail tip | 53 | 53 | not labelled by people |

The scored pose model (`final_both`, trained on none of these rigs) against those labels, behind the finder
that trained on the rig so that the finder is not the limit (`score_models.py`, `runs/rig_bodies/models.csv`;
right = within a tenth of a body length):

| Point | Fork track | Maze | Hex maze |
| --- | --- | --- | --- |
| Tail base | 21 of 23 | 21 of 22 | 15 of 18 |
| Left hip | 15 of 23 | 21 of 24 | 17 of 21 |
| Right hip | 14 of 22 | 21 of 23 | 20 of 23 |
| Tail tip | 5 of 17 | 18 of 23 | 4 of 13 |

- Hips are right in about two frames of three in the fork track and in five of six elsewhere, and the model
  gives every one of them a confidence of 0.5 or more, so its confidence does not mark the wrong ones here.
- Tail tips: the hex maze's 4 of 13 is the finder's box, not the pose model. Behind a finder that never saw
  the hex maze (`room`, `without_hexmaze`) 11 of 13 are right; the finder that trained there leaves the
  labelled tip outside its box in 10 of 13 frames. People labelled the hex maze down to the shoulders, so the
  299 boxes it was trained on there cut off the rear of the rat. The finder now learns only from frames with a
  label at the back end of the body (`finder_images`). The fork track's tail tip is poor behind every finder (3 to 5 of 17).
- Agreement between two runs of one model is not correctness: both put hips on the outer edge of the white
  flank patches. Against people the check exists only for the lights and the tail base.
- Small counts, one look, after the test scores were seen. The round cost 1.83 million tokens for 120
  labellings of a frame, about 15,000 each.

### One model on the whole image

DeepLabCut's usual arrangement for one animal is a single model on the whole image; ours finds the rat first
and then places points in a crop. Whether that is better had not been tested. `whole_frame` is a single
HRNet-w32 on the whole image, trained on the same frames from the same ImageNet start for the same 30 epochs
as `crop_plain`, a crop model scored behind the rat finder `room` (which never saw the three test rigs). Share
of points usable at 5% wrong, all points with enough labels (`records/scripts/release/whole_frame_score.py`
and `whole_frame_by_rig.py`; the test rats and rigs after the fact):

| | Whole image, two seeds | Find, then crop | Scored model `final_both` |
| --- | --- | --- | --- |
| Validation rats (621 frames) | 83.3, 83.9 | 81.0 | 86.1 |
| New rats (1,129) | 89.9, 89.8 | 90.8 | 91.9 |
| New rigs (7,178) | 44.6, 40.7 | 32.3 | 38.9 |
| fork track alone (rat found in 55.9%) | 48.7, 46.5 | 30.4 | 38.3 |
| maze alone (92.6%) | 86.5, 86.8 | 81.0 | 83.4 |
| hex maze alone (99.4%) | 53.6, 50.0 | 48.8 | 50.0 |

- Find-then-crop is not shown to be better. In rigs the model knows the two are within 1 to 3 points either
  way; in the new rigs the whole-image model is ahead by 8 to 12, and most of that is the fork track, where the
  finder lost the rat in 44% of frames. A single model has no finder to lose it.
- Where the finder does find the rat (hex maze) the difference is 1 to 5 points, and the two whole-image seeds
  differ by 4, so nothing is shown there.
- The whole-image model is worse at the smallest point: nose usable at confidence 0.5 in 19 to 27% of
  validation frames against 50%, and 63 to 78% against 87% on new rats. It is better at the tail base on the
  validation rats (88 against 69%).
- One find-then-crop run against two whole-image seeds, and neither has the scored model's other changes
  (SuperAnimal start, mirrored images, empty scene). The released model's finder was trained on every rig, so
  it finds the rat in these three; the comparison there would need the pose models scored behind it.
- DeepLabCut pads an image to a multiple of 32 pixels at a random place, also when it predicts, so a whole-image
  model gives other points each time and shakes from frame to frame in a video (tail base 2.8 pixels, 1.0 with
  a fixed place). `predict.open_whole` fixes the place. The table above was made before that.

### More body labels, and balancing by rig

Six whole-image models on the 13 test rats, padding fixed, two seeds each (12-26):

| Trained with | Lights of 413 | Sure lights in a wrong place | Hips + tail base of 523 | Tail tip of 143 |
|---|---|---|---|---|
| before (`next_whole_vary`) | 408, 405 | 1, 4 | 419, 417 | 111, 113 |
| 500 more frames with body labels (`full_whole_vary`) | 400, 400 | 7, 7 | 427, 419 | 112, 117 |
| those, and rigs balanced (`rigs_whole_vary`) | 399, 405 | 3, 3 | 432, 428 | 116, 112 |

- A few body points gained for a few lights lost. The lights matter most, so `next_whole_vary` stays. Balancing
  is not shown to help: its worse seed beats the better one without it by one body point.
- **A light found in more frames is not a better light.** One seed was sure of the green light in 89% of a
  recording against 79 to 82% for the others; the extra frames had the light hidden, and it was put beside the
  red one. Another found most in a second recording because it took a lamp for the light in 2% of frames. Count
  steps, points on known lamps, and the two lights closer than half their usual distance.
- In 72 points looked at that a model was sure of and both labellers called hidden, about 1 in 8 hips and tail
  bases were plainly wrong and at least 10 of 24 tail tips: under a bar, on a wire's end, outside the picture.
- Training against test error: the lights and tail base are right as often on new rats, the hips 97 to 99% on
  training frames and 88 to 93% on new rats.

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

### A finder trained with more variation, for the next version

`release_vary` is the released finder's recipe with `--vary` (10 epochs, 193 min; 2026-12-19). Checked on the
same eight whole recordings, behind the same pose model, beside the present finder. Both trained on these
rigs, so this shows the cost where a finder already works, not the gain in a new rig.

- Validation videos (164,725 frames): both LEDs found in 93.15 to 99.04% of frames with the present finder
  and 93.15 to 99.00% with the new one, never more than two LED gaps apart where both find them.
- Body points flicker a little more with the new finder: about 90 more frames flagged for a jump or a
  swapped side (tail middle 330 against 292, tail base 154 against 115, hips swapped 17 against 3). No LED
  jumps with either.
- Fork-track recordings: caius the same (97.9 and 96.7%), aro half a point lower (72.5 and 82.3 against 73.0
  and 82.7).
- The gain it is adopted for was measured by finders that had not seen the rig (above): rat found in 91 and
  85% of fork-track frames against 76 and 69, on two seeds.
- It goes into the next saved model together with the next pose model; `shared-1` is unchanged.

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

## SLEAP

Spyglass's coming position pipeline will accept SLEAP models as well as DeepLabCut ones, so the same shared
model is wanted for SLEAP. What SLEAP's authors recommend, and where our frames do not fit what they assume,
is in [sleap-practices.md](sleap-practices.md). Two things to remember before any SLEAP training:

- SLEAP trains a point that is missing from a frame as "not there". Most of our points are missing from most
  frames because that project never labelled them, so our labels cannot be given to SLEAP as they are.
  This holds for sleap-nn 0.3.5; the 0.4 pre-releases can leave unlabelled points out of training.
- sleap-io's reader of our label file takes the "not labelled" mark for a placed point. Convert with our own
  code.

What was trained and how it scored is in the same document, under "What we measured". In short, for the three
points nearly every project labelled, SLEAP's whole-frame model with lighting variation and empty frames
scores 82 to 90, 88 to 90 and 57 to 65% on validation rats, new rats and new rigs over three runs, against
96.2, 92.7 and 61.5% for the DeepLabCut model: behind on rats in known rigs, level on new rigs. With six
points it is 7 to 28 points behind, on an eighth of the frames. Two runs of the same SLEAP settings differ by
up to 5 points on three points and 11 on six, so compare settings with two seeds a side. Things that cost
time:

- The generated settings stop after 5 epochs without improvement, before the learning rate is ever lowered.
  Their trainer guide says 10 (`trainer_config.early_stopping.patience=10`). That scored higher on rats in
  known rigs in both seeds; the lower score on new rigs is about the size of the spread of two seeds.
- A setting missing from the generated file needs a `+` in front on the command line, or the run dies at
  launch.
- Empty frames must not go to the centre model as we have them: it then reports no rat in half the new-rig
  frames.
- Scoring with `sleap-nn predict` starts hundreds of threads. Cap them (`OMP_NUM_THREADS=8`), and keep to
  about seven trainings at once on a 96-processor machine.

## Adapting to a rig with a few frames that carry the body points

The fork track and the maze were labelled with lights, `head`, `back` and tail base, never
hips or spine. Claude added the standard body points to 130 of their frames, one labeller a
frame, given people's lights and tail base (`rig_bodies/TASK-standard.md`,
`collect_standard.py`): 100 on a training side (fork track: aro, embry, marcus, quil; maze:
jacob, seth) and 30 held out (caius, james, peter; charlie, emmett). Hips and spine were
placed in nearly every frame and lie where people's do in other rigs (hips 60% of the way to
the tail base, 0.15 to 0.20 body lengths to the side). Ears and nose were called hidden in
all but a handful, so nothing here is about them. The labelling cost 17,800 tokens a frame.

With these labels the body can be scored in a rig a model has not seen. Two pose models
trained on the standard set without the fork track, on all 169 hip labels there: hips
within a tenth of a body length 55 and 56%, and usable (that and confidence 0.5) 53 and 44%;
spine usable 28 and 25%; tail middle 70 and 80%; tail tip 28 and 33%.

Continuing such a model for 2,000 steps (five minutes) on the fork track's training-side
frames, mixed half and half with what it trained on (`rig_bodies/adapt_rig.py`), scored on
the three held-out rats (72 hip labels in 39 frames, 30 spine labels):

| frames | hips usable | spine usable |
| --- | --- | --- |
| none | 49, 54% | 33, 43% |
| 50, lights and tail base only | 46, 68% | 13, 20% |
| 10 with body points | 93, 96% | 87, 90% |
| 25 with body points | 94, 96% | 87, 93% |
| 50 with body points | 94, 94, 96% | 87, 90, 97% |

On the 45 hips two labellers agreed on, 23 are usable before and 42 or 43 after. Lights and
tail base do not fall; the lights rise by 2 to 10 points with or without the body labels.
The tail tip stays at a third.

So the body labels, not the sight of the rig, move the hips and spine, and ten frames
spread over four rats did as much as fifty.

Most of that hip gain is a steady offset, not scatter. Before adapting, the model puts the
hips at 0.54 to 0.56 of the way from the lights to the tail base; Claude's labels are at
0.61 and 0.63, and people's in the training rigs at 0.61 and 0.58. With each hip's median
offset taken out, the unadapted models are within a tenth of a body length in 85 and 89%,
not 58%. Adapting moves the model's hip 0.06 to 0.09 body lengths back to Claude's spot,
which is as much a matter of definition as of error. What the labels add beyond that is
85-89 to 94-96% in place and 75-94 to 100% of hips confident. For the spine the offset
explains little (57 and 77% before with it taken out, 93 to 97% after). The criteria for the 50-frame runs were written
before the result; the smaller sizes and the control were added after it.

Limits: one rig, three test rats, 39 frames. Claude placed both the labels that trained and
the labels that score, so a habit of its own in placing hips would not show. The spine
points are 0.10 body lengths apart with almost no spread, which suggests they were placed by
rule from the lights and tail base. Other rigs were not scored after adapting.

### Body labels in one rig, scored in another

Two pose models were trained as the two above, without the fork track, with the 290 body
labels Claude placed in 48 maze frames of two rats added and shown ten times as often
(`release/bodies_pose.sh`). The criteria were written before training. On the fork track,
which none of the four models trained on, control seeds and then the two with the labels:

| | control | with maze body labels |
| --- | --- | --- |
| hips usable, 169 labels | 53, 44% | 82, 79% |
| spine usable, 130 labels | 28, 25% | 71, 75% |
| tail middle usable, 40 | 70, 80% | 83, 93% |
| tail tip usable, 40 | 28, 33% | 40, 48% |
| hips confident | 96, 76% | 100, 99% |
| hips within a tenth, offset taken out | 87, 85% | 90, 91% |
| spine within a tenth, offset taken out | 68, 63% | 85, 91% |

Lights and tail base are unchanged. Hip confidence no longer swings between saved epochs:
97 to 99% of the fork-track sample at every epoch of both seeds, where the controls dip to
84% and 27%. So about fifty frames with the body labelled in one whole-room rig steady the
body points in another that has none. For the hips most of what remains is the offset
between the model's hip and Claude's; for the spine the placing itself improves. In the
maze, on two rats whose body labels were not trained, hips are usable in 96 and 94% against
57 and 43%.

The labellers were told about where along the body the hips and spine lie, counted from the
lights, and their labels sit at those places with little spread. Until that is checked with
labellers who are given no such figure, treat the offsets here as open (they are settled in the next section).

## What a point's name means

### A figure in the instructions becomes the label

Every body label Claude drafted before 2026-12-22 was made from instructions that said the hip lies "60% of
the way from the LEDs to the tail base". On 170 frames labelled again without any such figure (two
labellers, each seeing its own crops in its own order), the hip moved to 0.72 to 0.78 of the way. The
earlier drafts' agreement with people's labels was therefore partly the figure's doing, and so was the
agreement between two labellers given the same figure.

- Instructions say what the point looks like on the animal, never how far along it is. The guide
  (`docs/labelling-guide.md`) has no such column any more.
- An example picture is an instruction too. The first one showed people's hips beside a definition that
  asked for another spot; it was redrawn from labels that follow the definition, on frames no test uses.
- Try a definition on a few frames that already carry labels before labelling at scale. Thirty frames
  showed that people's hip and the hip as we had described it are two different spots.

### Where the hip is

Places are along the line from the lights (0) to the tail base (1).

| who | name | place |
|---|---|---|
| SuperAnimal | `midside` | 0.48 |
| people in this lab | `hindJointL`, `hindJointR` | 0.56 to 0.61, the middle of the flank |
| SuperAnimal | `hip` | 0.68 |
| Claude, by "the widest part of the haunch" | `hindJointL`, `hindJointR` | 0.65 to 0.78 |

The name now means the haunch (a person, 12-22: definitions should agree with anatomy). People's flank labels
stay in the dataset and are not trained with `--standard` (`redefined` in `keypoints.yaml`). About 110
frames with haunch labels, ten of them in each rig people had labelled at the flank, moved the model's hip
to the haunch: 90% of hips usable in the scoring frames against 26% before, with lights and tail base unchanged. The front two
spine points and the tail points kept people's spots: labellers find those from words alone, within a tenth
of a body length in 83 to 94% of frames.

### Which labeller

The same thirty frames went to several labellers. Being right where a point is placed is not enough to
judge by: Opus 5.5 was as accurate as Fable 5.2 but hid seven tail tips that people and Fable had both
placed, and gave agreed hips in 18 frames against 26. Count agreed points per frame as well as how far
apart they are. Results are in `records/log.md` under `opus-test-01` and after.

### Checking labels with other agents

- Put known errors in. Thirty-two reviewers were given 1,358 labels with 93 wrong on purpose. Opus 5.6 found
  96% of the swapped and far-moved ones, Sonnet 5.5 65%, and Sonnet's own objections were mostly mistaken.
  Without the planted errors both would have read as "99% of labels are right".
- Neither noticed most hips moved 0.15 body lengths forward. A reviewer who sees a label accepts a near
  miss. Where a point belongs is settled by labellers who see no label, not by review.
- About 1% of the agents' labels and 2% of people's were off by more than a tenth of a body length; most of
  people's were tail bases. The agents' were hips on the inner edge of a pale flank patch in dark rats.
- `spine1` and `spine2` are placed 0.05 and 0.07 body lengths further back by agents than by people.

## Thirteen rats no version had seen

12-24. One recording each, its first 30 minutes, drawn from file names; 24 random frames, labelled by two Claude
labellers who saw no model's points; the marks were written before any score. Usable is within 0.1 body lengths at
confidence 0.5. Two seeds each. "New rigs" are those of laurent and isaac, and those of fern and shylu, where no
ring lights had been seen before. The known ones are the fan and the spoke maze, learned from one rat each.

| Model | Lights, of 413 | In known rigs, of 228 | In new rigs, of 185 | Hips + tail base, of 523 |
| --- | --- | --- | --- | --- |
| `shared-1` | 369 | 186 | 183 | 335, its hips by the old definition |
| best one before this round (`body_without_back`) | 374, 369 | 192, 186 | 182, 183 | 413, 419 |
| **`next` behind `next_finder` (`shared-2`)** | **405, 406** | 224, 223 | 181, 183 | 420, 428 |
| the same finder, pose model without the scene, mirroring and variation (`next_crop`) | 403, 402 | 222, 220 | 181, 182 | 373, 379 |
| no finder, plain (`next_whole`) | 402, 396 | 220, 215 | 182, 181 | 381, 398 |
| no finder, with variation (`next_whole_vary`) | 408, 405 | 226, 225 | 182, 180 | 418, 413 |

- **Forty frames of a rig teach it.** One rat of the fan maze and one of the spoke maze were labelled, 40 frames each.
  In three other fan-maze rats the lights went from 58-94% to 94-100%, and Pippin's lights now jump 78 times in 54,000
  frames, not 1,161 (`body_without_back`) or 1,648 (`shared-1`).
- **More labels of a kind the model already has gain little**: in ordinary rigs old and new are level.
- **One mark was missed, and is written down as missed.** `shared-2` was to be at most one light short of `shared-1` in
  any recording and is two short in Shylu (43, 45 of 45; the second seed 44). Both points lie right with too little
  confidence, beside a reflection. We kept the first seed, as chosen beforehand: taking the better one would be
  choosing on the test. With 45 labels a recording, a margin of one light is tighter than two seeds of one model.
- **Is the finder needed?** For accuracy no: with varied pictures a model of the whole image finds as many lights. For
  steadiness yes: with the rat's green light hidden it calls a small lamp of the equipment at the picture's edge the
  green light (sc131, 59 and 129 jumps against 1 and 0). Behind the finder only the rat's surroundings are looked at.
- **What the pose model gains from the scene, mirrored and varied pictures is the body**, not the lights (`next_crop`).
- **One rat failed, L12**: a slanted camera, infrared light, a dark head, no lights. Nine labelled frames and
  `rat-pose adapt` took its hips and tail base from 2 and 6 to 56-59 of 63. The labels came from the same recording.
- **Whole-image models need an empty border**: at the picture's edge they lose confidence in a light that is half
  cut off. `predict.add_margin` puts 64 pixels around it. And DeepLabCut pads at a random place when it predicts,
  which shakes the points by 0.3 to 1.5 pixels; `open_whole` fixes the place.
- **Do not jump to a frame in a bare `.h264` recording**: the picture can be damaged. Read from the start.
- **File names do not say what a rat wears**: look at one frame before counting on its lights. Three of the first ten
  wore none, and sc18 one white light, which every model calls red or green at random.
- Nineteen more unread rats are listed in the log and stay unopened, for the next version.
