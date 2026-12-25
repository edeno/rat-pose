# Review of the hip mechanism and the replay remedy, 2026-12-19

Independent review of `docs/notes.md`, "Points nobody labelled in a rig are forgotten during
training", the matching entries of `records/log.md`, and the replay code (commits 93960be,
742018f). Read-only, CPU only. DeepLabCut paths are relative to
`.venv/lib/python3.12/site-packages/deeplabcut/` (`pep/` = `pose_estimation_pytorch/`).
Check scripts and their output are in
`/tmp/review-mechanism/` (scratch, not kept):
`pipeline.py` (training items with real annotations and synthetic noise images),
`loss.py` (a maze batch through the real model, targets and loss), `compare_json.py`,
`by_rig.py`, `blanks.py`, `quality.py`, `boxcheck.py`, `conf.py`, `release_env.py`.

## Verdicts

| Claim | Verdict |
| --- | --- |
| (1) Unlabelled points reach the loss as -1 with zero weight; training never teaches "no hips" there | CONFIRMED for our configuration, end to end |
| (2) So the cause is indirect: nothing holds the hip output and it drifts as shared features fit those frames | UNPROVEN. "Indirect" follows from (1). The stated rule ("unlabelled in a rig, so forgotten") is contradicted by the hex maze, and which indirect path it is has not been tested |
| (3) DeepLabCut's memory replay is the library's remedy for the same problem | The description of what the code does is CONFIRMED. "The same problem" is overstated, and three details differ in ways that matter for our remedy |

## (a) Evidence for each claim

### (1) CONFIRMED

The path of one top-down item, with the line that decides each step:

- `to_coco` writes -1, -1, -1 for an unlabelled point and 0, 0, 0 for a hidden one
  (`src/rat_pose/coco.py:134-135`). `COCOLoader.load_data` only converts to arrays and
  checks the point order against the config (`pep/data/cocoloader.py:95-101, 317`).
- `_annotation_to_keypoints` leaves flags alone (`pep/data/utils.py:393`).
- The transform keeps the third column. Out-of-bounds handling only touches points with
  visibility above 0 (`pep/data/utils.py:418-432, 500`), so the -1 coordinates never turn a
  -1 flag into 0. The same holds after the crop (`pep/data/dataset.py:268-271`).
- `HFlip` swaps whole rows, flag included (`pep/data/transforms.py:235-237`).
- `pad_to_length(..., 1, 0)` adds nothing for one animal (`pep/data/dataset.py:347`);
  `with_center_keypoints` is false in the config.
- The runner hands `batch["annotations"]` to the target generator
  (`pep/runners/train.py:441`), which reads `labels["keypoints"]`
  (`pep/models/target_generators/base.py:37-39`, `heatmap_targets.py:152`). That is the
  array `hip_targets.py:51` inspects, in the same order (row = channel,
  `heatmap_targets.py:158, 188`).
- Flag -1 sets the whole map's weight to 0 (`heatmap_targets.py:193-195`). With
  `gradient_masking: false` a 0 flag keeps weight 1 and a zero target (line 190 is skipped).
- The offset mask starts at zero and is set only around points with a flag above 0
  (`heatmap_targets.py:179, 196-204, 300`), so the offset loss ignores -1 and 0 points alike.
- Both losses are `sum(loss * weights) / count of non-zero weights`
  (`pep/models/criterions/weighted.py:48-53, 86-92`, `utils.py:35-46`).

Run on CPU:

- 1,500 draws of the released run's maze entries and 4,000 draws of all its entries, through
  our `varied_transform`, mirroring and `SceneTransform`: a -1 flag stayed -1 in all 110,323
  cells; no -1 became 0 or 2. Hips were -1 in 1,500 of 1,500 maze draws.
- A batch of 8 maze items through the real model (random weights), target generator and
  loss: every -1 cell has heatmap weight 0 of 4,096 and offset weight 0; the gradient on those
  output maps is exactly 0; the gradient on the final layer's weights of the 20 channels that
  no item in the batch labels is exactly 0.

One path does exist by which a -1 point gets flag 0 and full weight: when the augmented box
has zero width or height, every flag is set to 0 on a blank picture
(`pep/data/dataset.py:229-231`). It only teaches because we set `gradient_masking` to false
(`src/rat_pose/train.py:337`; DeepLabCut's top-down default is true,
`pep/config/base/head_topdown.yaml:14`). It happened in 0 of 5,500 draws (under 0.06% at
95%) and the picture is blank, so it does not explain anything here.

Hidden marks on hips: 80 of 35,933 released entries (50 haight-right, 30 unknown rig; frames
we labelled, repeated), none in the fork track, maze or sleep box. `hide_led_blanks` can only
produce LED rows (`src/rat_pose/train.py:78`).

Loss normalisation: nothing odd. Each supervised map counts equally within a batch, so a
batch of sparsely labelled frames gives each of its maps a larger share. It puts no gradient
on ignored channels.

### (2) UNPROVEN

What the code and stored outputs settle:

- The heatmap head is one 1x1 convolution from 32 shared features to 25 maps, and the offset
  head another to 50 maps (`loss.py` output; config `heatmap_config`, `locref_config`). The
  hip output is a linear read-out of features every point shares.
- The reported confidence is the raw heatmap value at its peak, clipped to 0..1
  (`pep/models/predictors/single_predictor.py:85-86, 147`). It is a regressed peak height,
  not a probability. A fitted labelled point reads 0.97 to 1.0.
- The optimiser is `AdamW(model.parameters(), lr=1e-4)`, so weight decay is PyTorch's default
  0.01 on every parameter, in one group (`pep/runners/train.py:755-756`). A weight with zero
  gradient still shrinks by lr x decay = 1e-6 a step (measured: -0.96e-6 to -1.07e-6). Over
  the 24 epochs at 1e-4 of the released run (4,491 steps each) that is at most 10%. It
  applies to every frame alike, and 93% of batches hold a hip-labelled entry, so it is not
  the cause.
- Batch-norm statistics are frozen: all 305 backbone layers are in evaluation mode during
  training (`pep/models/backbones/base.py:60-84`). Not the cause.
- The fall is there by epoch 18 at a constant learning rate, so the step at epoch 24 is not
  the cause.
- The same snapshot gives hips 0.86 to 0.89 on sleep-box frames with hip labels and on the
  hex maze, and 0.44 in the maze, so nothing global to the hip channel explains it. A fall
  on one kind of frame has to come through the features those frames produce.

What contradicts the write-up's rule. Median hip confidence, left and right, and share at
0.5 or more, from `runs/hip_confidence/`:

| Frames | Model | Epoch 6 | 18 | 24 | 30 |
| --- | --- | --- | --- | --- | --- |
| maze | `release` | 0.75, 0.69 (99, 97) | 0.48, 0.48 (44, 45) | 0.60, 0.60 (75, 70) | 0.44, 0.43 (37, 30) |
| fork track | `without_fork-track` | 0.78, 0.80 (98, 97) | 0.62, 0.56 (81, 72) | 0.51, 0.46 (54, 36) | 0.52, 0.45 (56, 34) |
| sleep box, back labelled | `final_both` | 0.69, 0.67 (92, 92) | 0.62, 0.62 (82, 85) | 0.57, 0.56 (73, 68) | 0.56, 0.56 (71, 73) |
| hex maze | `release` | 0.81, 0.76 (95, 94) | 0.86, 0.85 (98, 98) | 0.86, 0.86 (99, 99) | 0.89, 0.87 (98, 99) |

- The hex maze has 2,450 training frames in the released run, more than the maze (2,140),
  no hip label and no body label except forelimbs in 299 frames. Its hips rise. So "nobody
  labelled the point in the rig" is not sufficient. The log's reason, "a tenth of the frames",
  does not separate it from the maze.
- In the fork maze 6,650 of 8,331 frames have no hip label, and hips are not reported lost
  there.
- What the three affected sets share is one labelling scheme: `back`, `head`, tail base and
  lights. `back` and a hip are never labelled in the same frame: 0 of 35,933 released
  entries (7,443 with `back`, 10,332 with a hip). The hex maze supervises no body point at
  all. So the fall goes with "other body points are supervised here and hips never are", not
  with "hips are unlabelled here".
- The three sets are also the same 12 rats. Rig, rats and labelling scheme cannot be told
  apart with these frames, and "carries to a similar rig" is equally "same rats".
- The size is overstated by the share at 0.5. The median falls from about 0.75 to 0.45-0.55.
  Because it ends at the threshold, a wobble of 0.1 between snapshots moves the share by 30
  to 40 points (maze, `release`: 0.48, 0.60, 0.44 gives 44, 75, 37%).

Not tested: whether the features of those frames change (backbone) or the hip read-out
moves away from them. One inference-only check separates the two: put the epoch-6 rows of
`heads.bodypart.heatmap_head.final_conv` for the two hips into the epoch-30 model and score
the same 600 maze frames. If confidence returns, the read-out moved; if not, the features did.

### (3) Description CONFIRMED, "same problem" overstated

What `pep/modelzoo/memory_replay.py` does:

- It runs the starting SuperAnimal pose snapshot inside the ground-truth boxes
  (lines 91-105; called with `weight_init.snapshot_path`, `pep/apis/training.py:287-297`).
- Elements equal to -1 are replaced by the prediction (lines 230-233). A filled point under
  `pose_threshold` goes back to -1, the rest become visibility 2 (lines 236-240). The
  default threshold is 0.1 (`pep/apis/training.py:221`), not 0.6.
- The box test (IoU under 0.7 drops the animal, lines 224-228) compares the ground-truth box
  with the box that was given to the model, so it never fires.

Three differences from the write-up:

- It is only for fine-tuning one project from SuperAnimal with the SuperAnimal output layer
  kept. `memory_replay=True` with `with_decoder=False` raises (`core/weight_init.py:59-65`,
  `memory_replay.py:312-319`). The model then outputs all 27 SuperAnimal points
  (`pep/modelzoo/config.py:131-133`, `pep/models/model.py:217-231`). We train with
  `with_decoder: false`: our output layer starts from random values, so no SuperAnimal hip is
  there to forget, and the library's replay cannot be switched on for our model (our LEDs
  have no SuperAnimal point).
- Only points the project does not have at all are filled. They are the ones set to -1
  (`modelzoo/generalized_data_converter/datasets/base.py:223-226`). A point the project does
  label but left blank in a frame is 0, 0, 0 (`.../single_dlc.py:68-74`) and is not filled.
- Its problem is a pretrained channel with no label anywhere in the new data. Ours is a
  channel trained from scratch that has labels in other frames. For pooling datasets with
  different point sets the library's own tools only mask with -1 (same `base.py` lines,
  `.../multi.py`), which is what we already do.

Nothing else in the library targets this. `gradient_masking` and `background_weight` only
change how flag 0 is treated. `with_decoder` with a conversion table would start our hip,
ear, nose and tail-base channels from SuperAnimal's but would not hold them.

## (b) Other causes, by how well they explain a fall specific to these frames

1. Two labelling schemes that never share a frame, read out of 32 shared features (above).
   Fits every row of the table, including the hex maze. Not tested.
2. The hip read-out fitting its own labelled frames (29% of entries, the frames we labelled
   shown up to 30 times) while its value elsewhere is uncalibrated. The swap check above
   separates this from 1.
3. Same 12 rats in all three sets (data, not code). Cannot be excluded.
4. The threshold statistic. Not a cause, but it turns a fall of 0.25 in the median into
   "99% to 30%".
5. Ruled out in our code:
   - Weight decay and batch-norm: see (2).
   - Box lost in augmentation: 0 of 5,500 draws.
   - `hide_led_blanks`, `hide_lab_blanks`: LEDs only.
   - `mirror_images`: pairs are redLED_L/R, earL/R, forelimbL/R, hindlimbL/R, hindJointL/R,
     all correct. The docstring says the LEDs keep their names, but the code swaps
     redLED_L and redLED_R, which is right.
   - Scene channel: passed as a mask, so it gets every flip, turn, rotation and padding and
     none of the brightness changes (`src/rat_pose/scene.py:134`).
   - `balance`, `--repeat-added`, `--tail-room`: flags are identical across repeats; maze and
     fork-track frames are each shown once.

## (c) The replay implementation

Checked on the two files and correct:

- `without_fork-track_replay/pose/annotations/train.json` differs from
  `without_fork-track/...` only in cells that go from -1 to visibility 2: 247,677 cells in
  31,098 of 31,358 entries, 211,823 in 24,610 of 24,841 distinct frames.
- Images, ids, boxes, areas, `num_keypoints` and `box_source` are identical. No human label
  or hidden mark changed.
- No filled point lies outside its box. Repeats of a frame are identical.
- Coordinates equal the stored predictions, all at 0.6 or more. The stored boxes equal the
  training boxes (largest difference 0.0).
- No LED, nose, forelimb or hindlimb is filled.

Defects, most important first:

1. Any blank is filled, not only points a project never labels
   (`src/rat_pose/train.py:167-172` asks only whether the frame has a row for the point).
   8,566 filled points are in videos that label that point in 30% or more of their frames,
   1,001 of them in videos that label it in 80% or more. There a blank mostly means the
   person could not place it, the reasoning `hide_led_blanks` already uses for LEDs. The
   teacher fills 95 to 98% of those blanks for ears, hips and spine. Failing case: a
   fork-maze video that labels the left hip in most frames, one frame with the hip covered:
   it is now trained as present at the teacher's guess. DeepLabCut's replay does not fill
   these.
2. Filled points cannot be told from human labels: they are written as visibility 2
   (`src/rat_pose/coco.py:152`). Only `num_keypoints` (line 167) still counts humans. Failing
   case: any count or check made from this `train.json`, or a second replay made from this
   run, treats 61% of the supervised maps as labels. Visibility 1 would train the same
   (`heatmap_targets.py:196`, `pep/data/utils.py:500` test "above 0") and keep them apart.
3. The 1,000-label rule does not limit what it was added for (`train.py:168-170` counts
   labels, not the ratio). Filled against human labels in distinct frames: earR 19,720 to
   1,427 (14 to 1), hoodBase 21,480 to 2,043 (10.5 to 1), earL 9 to 1, hips 5.8 to 1, spine 10
   to 1, tailMid 5.4 to 1, head and back 3.9 to 1. The nose was excluded at 907 labels.
4. Whole rigs are filled where the teacher never had a body label. The hex maze has no human
   body label except forelimbs, and gets 25,585 filled points in 2,450 frames, 806 of them
   tail tips, where the project's own check found 4 of 13 tail tips right. `head` and `back`
   exist in one labelling scheme and are filled in 8,254 and 8,266 fork-maze frames that
   have none. 41,306 filled points (19.5%) are in 4,467 frames with a head-only box, which
   `coco.py` itself calls a guess.
5. `--repeat-added` multiplies the filled points of the 296 frames we labelled: 1,554 points
   become 21,870 entries, 8.8% of all filled entries from 1.2% of the frames
   (`scripts/train_shared.py:164-165` runs after `to_coco`). These are the frames chosen as
   hard.
6. The printed count is before the box test (`scripts/train_shared.py:161`): 212,278, the
   figure in the log, against 211,823 written. 455 were outside the box, 446 of them tail tips.
7. Cells people disagreed on, or whose label a correction removed, are filled: 39 of 54
   disputed cells and 35 of 209 removed ones. `replay_points` never sees `disputed` or the
   corrections for body points (`scripts/train_shared.py:160`).
8. Nothing checks that the predictions were made in the entry's box, though the parquet
   stores it (`coco.py:146-152`). `run.json` records the path, not a hash or the threshold.
   `replay_predictions.py:46` needs a detector snapshot at epoch 10 that it never uses.

Left and right in the filled hips, measured against the line from the human LEDs to the
human tail base: in the maze the filled left and right hips are on the expected sides in
93% and 94% of frames, as human labels are in the fork maze and haight rooms (88 to 97%).
In the sleep box 83% and 76% (human 87% and 81%), and both filled hips are on one side in
35% of frames against 24% for human labels: the 3,886 and 3,588 sleep-box hips are noisier.

## (d) Design risks and the read-outs that would expose them

- The threshold selects almost nothing. At epoch 6 the teacher is at 0.6 or more in 92 to
  95% of all frames for hips, head, back, hoodBase, spine and tail base, and at 0.9 or more
  in only 4 to 24% (back 7%, ears 4%). Most filled points have teacher confidence 0.6 to 0.9
  and are trained as a peak of 1.0.
- Confidence will rise by construction. 61% of the supervised maps of the new run are filled
  ones (247,677 of 405,044), 12.9 supervised maps an entry against 5.0, and filled points
  are positives almost everywhere. "Hips at 0.5 or more in the fork track" is therefore not
  evidence of a fix. Read-outs:
  - position against human hip labels in the fork track and maze, at equal coverage,
    against `without_fork-track` at epochs 6 and 12 (the teacher and the free alternative of
    stopping early). The 23 agreed frames a rig cannot show it: 17 of 23 against 11 of 23 is
    p = 0.13 in an exact test. About 100 hip labels a rig are needed;
  - the share wrong among hips at 0.5 or more;
  - hip confidence where there is no hip: crops shifted off the hindquarters, frames
    without a rat. Low before, it must stay low.
- The student can at best copy the teacher on filled points. Epoch 6 of the released model
  had fork-track hips right in 17 of 23 and 17 of 22 agreed frames; the teacher itself
  (`without_fork-track` at epoch 6) has no hip score in the log. Report the student's
  distance to the teacher next to its distance to the human labels.
- Cost to labelled points is not measurable in this run. Each human label's share of a
  batch falls about 2.6 times, and `--every-split` leaves no known-rig frame held out. The
  only test is the fork track by point (lights 95, tail base 87, back 80, head 59, nose 70
  for `without_fork-track`), one seed each, where the scored model's two seeds already
  differ by 0.06 to 0.12 in median hip confidence. A replay run without `--every-split`, scored on
  the validation rats, would give the cost.
- The run changes 11 points in every rig at once, so it cannot test claim (2). A hips-only
  fill in the frames of the `back` scheme would. Filling everything except those hips would
  be the control.
- The teacher was trained on these frames with these labels. The 91 to 99% agreement on
  labelled points says nothing about unlabelled ones. DeepLabCut's teacher is the starting
  model, which never saw the project's labels.

What I would change, in order: fill only points a video or project never labels; start with
hips in the `back`-scheme frames only; write filled points as visibility 1; cap filled to
human labels per point near 1 to 1; leave out rigs with no body label and tail points where
the teacher is known to be poor; run the read-out swap check before more training; compare
against stopping at epoch 12, which the log already shows keeps most hips at no cost.
