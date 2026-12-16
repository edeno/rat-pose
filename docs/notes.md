# Project notes

How the dataset and model are being made, what we learned, and what to watch. Update this when
something surprises us. Single decisions go in the [log](../records/log.md).

## Process so far

| Step | How to repeat it | Result |
| --- | --- | --- |
| 1. Merge the lab's labels | `rat-pose build-dataset` ([README](../README.md)) | 17,857 training frames, 42 rats |
| 2. Hold out rats and rigs | `src/rat_pose/splits.yaml` | 3 validation rats, 6 new rats, 3 new rigs |
| 3. Score existing models | `predict_tf.py`, `train_one_animal.py`, `score_baselines.py` | [baselines](baselines.md) |
| 4. Test Claude as a labeller | `records/labelling-trial/` | [trial](drafting-trial.md): 89% of points right |
| 5. Build a hard test set | `records/hard-01/`, `records/hard-02/` | 149 frames, `src/rat_pose/hard_leds.csv` |
| 6. Train the shared model | `train_shared.py` | run `first`: 2.6 h on two GPUs |
| 7. Choose a saved version | `choose_snapshot.py` | pose 24, finder 2. See the [log](../records/log.md) |

Packages are pinned in `uv.lock` (DeepLabCut 3.0.3). `train_shared.py` saves its settings, seed, git
commit and checksums of the data in `run.json`. The one-rat baselines only save their settings.

The dataset is built from live projects, so building it again later can give more labels.
`records/dataset.md` has the checksums and counts of the one in use. Moving the repo breaks the
image paths in `data/`, which are absolute.

## Who labelled what

Every run so far was trained only on labels made by people, the 127,583 points of the lab's projects.
The frames added since (below) start from a model's or Claude's draft and will be in the next runs.
Training adds one kind of label by rule: 888 blank LEDs marked "not there" (see `hide_led_blanks`).

| Round | Frames | Labelled by | Checked by | Used for |
| --- | --- | --- | --- | --- |
| Pilot and trial | 25 + 100 | Claude, blind to human labels | scored against human labels | measuring Claude only |
| hard-01 | 19 | Claude, all points | a person, every frame | LED test labels |
| hard-02 | 130 | Claude, LEDs only, blind | compared with older labels; a person settled 4 frames | LED test labels |
| rear-01, rear-02 | 63 | models, then Claude | a person, every frame | training |
| light-01 | 50 | models, then Claude | a person 14 frames, Claude the 36 clear ones | training |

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
  Claude), if that recording normally labels the LED.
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

- The box is drawn around the labelled points, so it leaves out the tail wherever nobody labelled the
  tail tip (79% of the rat finder's frames). The finder learns that, and the pose model never sees the tip.

**About checking labels**
- People accept a plausible point that is already placed. Of 16 drafts that disagreed with an older
  label, 14 were accepted unchanged. So a checked draft is not independent evidence: label blind,
  compare, and show a person only the disagreements.
- Claude's confidence is useful: in the trial, nothing above 0.9 was wrong.
- The middle of the tail is hard to place by eye. Follow the tail from base to tip and take the halfway
  point (`trace_tails.py`), then look at the line that was followed.
- Do not draft ears that the headstage covers. The models place them from the shape of the head, and a
  person has to delete them.

**About code**
- Reviewing everything before the first long run paid off. It found labels that would have taught the
  rat finder the wrong thing, and folders that were skipped without a message.
- `glob` skips folders it may not open, and pandas `groupby` drops missing keys. Neither says so.

**About DeepLabCut**
- By default, hidden points teach a two-step model nothing. Set `gradient_masking: false`.
- For a two-step model, `bbox_margin` and the pose model's `affine.scaling` do nothing: the crop follows the
  box. The rat finder undoes most of its own resizing. So neither part sees rats at varied sizes.
- Training cannot use mixed precision without patching it.
- If the rat finder is trained separately, it silently skips the SuperAnimal weights.
- DeepLabCut's own "best" snapshot ignores confident answers on hidden points. Choose with our scores.

## To look at

- [x] Extra image variation (`--vary`) helps a lot in rigs left out of training: 68 to 80% usable at 5%
      wrong. With it, train for the full 30 epochs; without it, 6 were as good.
- [ ] On the rear, a rat's own model is usually right where it and the shared model disagree (20 of 30
      against 3). Try its confident points as drafts for curled and dark frames of training rats.
- [ ] The rat finder loses the rat in about 1.5% of frames in the sc131 maze. Trained for all 10 epochs it
      mostly returns nothing there, where finder 2 of the first run put the box elsewhere. Choose the
      finder by whole videos, counting a wrong box as worse than none.
- [ ] The rear is the hardest part. In sc131 the tail base jumps mostly when the rat is curled up with its
      head beside its rear. Pick frames for the 500 by curled posture and tail base jumps, not by darkness.
- [ ] Offer filling of short gaps: a straight line over up to 0.5 s is within 0.10 body length 95% of the
      time. Leave longer gaps unknown. Wrong points that stay put must be found first.
- [ ] Compare LED turning with the gyroscope on new videos (`records/scripts/first_run/compare_sensor.py`).
      It finds confident LED mistakes that need no labels, such as a glow on the wall. Head tilt gives
      false alarms, so look at the frames. Check frame times and how the sensor is stored first.
- [ ] Do tracks on whole videos obey a rat's mechanics (LED spacing, body lengths, speed, acceleration)?
      Measure the limits from hand labels, and check raw tracks before any smoothing.
- [ ] Draw boxes the same way in every frame, whether or not the tail is labelled, and retrain the finder.
- [ ] Dark sleep-box frames with a curled rat: spine and hip points are weak there.
- [ ] Does treating blank LEDs as hidden help? Train both ways, compare on validation rats.
- [ ] Tail base: the main weakness of existing models, and the only misses when learning 20 images.
- [ ] Does the model invent a red LED for rats that only have a green one, such as `jacob`?
- [ ] More frames with covered LEDs (20 now) and reflections (45). The aim is 50 of each.
- [ ] `whiteLED`, `spine3`, `spine4` and `spine5` have no training labels, so ignore those outputs. Each paw
      has 13 to 21 training labels but about 800 to 1,200 in the held-out rigs.
- [ ] SuperAnimal start: no clear gain after 30 epochs in rigs seen in training, 3 to 5 points after 6 to 12.
      Check new rigs with `practice_imagenet`. Without it, its non-commercial licence need not apply.
- [ ] Run `first` fits its training frames almost perfectly but not new rats. Prefer more varied images and
      labels from more rats over larger models or longer training. Try 6 to 12 epochs.
- [ ] Correct the likely label errors in the validation frames (5 listed in the log) with a person's check.
- [ ] Choose settings for new rigs with `--practice`, which leaves four rigs out of training (see
      `splits.yaml`). Compare with and without `--vary`. Scoring takes about 5 minutes per saved version.
- [ ] Later: test whether Spyglass can import a two-step model . If it
      cannot, import the finished poses instead.
- [ ] Compare on validation rats, one change at a time: pose batch 32 with a learning rate of 2e-4 (2.3
      times faster), then box jitter, rotation and brightness changes. A short test could not tell them apart.
- [ ] Check the point definitions with the people who labelled the projects.
- [ ] Report `toby` with its label errors in mind, and `jacob` with a body length about 10% long.
- [ ] White-LED rats (9) are left out. Revisit if someone knows where that LED sits.
- [ ] Does the rat finder work for rats it never saw with a body label (`army`, `chimi`, `senor`,
      `wilbur`) and on the narrow linear-track camera? Those frames are left out of its training.
- [ ] `toby`'s body length may be too long: its LEDs are closer together, relative to it, than other rats'.
- [ ] Define `head`, `back`, `redLED_L` and `redLED_R` with the people who labelled them.