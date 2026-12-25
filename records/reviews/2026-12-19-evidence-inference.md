# Review of the 2026-12-19 conclusions: does the evidence carry them?

Independent review, 2026-12-19. Read-only, CPU only, stored files only (no inference, no training).
Scope: `docs/notes.md` "A rig the model has not seen" to "Body points in the three test rigs", and the
log entries from "Result 12:31" on. Scripts are in
`/tmp/review-inference/` (scratch, may be cleared; each is described
in the appendix well enough to redo). All were run as
`cd /path/to/rat-pose && OMP_NUM_THREADS=8 PYTHONPATH=src nice .venv/bin/python SCRIPT`.

## Verdicts

| | Conclusion | Verdict |
| --- | --- | --- |
| A | Hex maze 50% = two good lights + two failed forelimbs, failed "because few labels" | PARTLY: the split is right; the cause is not shown and the data point elsewhere |
| B | Two more whole-room rigs lift the fork track 77.0 to 81.3 | NOT SUPPORTED as an effect: the size of one seed-to-seed difference |
| C | A point a group of frames never labels is progressively forgotten there | OVERSTATED: true for hips in back/head-scheme frames only; refuted as a general rule by stored data |
| D | "Mostly confidence, not position"; "epoch 6 of release has the best hips" | OVERSTATED: positions degrade too (paired tests); "best" holds only for the model that trained on those frames |
| E | Variation helps the finder at 10 epochs; 30 epochs lose it; recipe = variation, 10 epochs | PARTLY: the 10-epoch gain is solid; the 30-epoch loss is one run; "no longer helps at 30" is wrong |
| F | Epoch 12 of the released pose model costs under a point on known rigs | OVERSTATED: 3 validation rats, another model, hard points lose 5 to 8 |
| G | Replay test as launched | PARTLY valid: can show cost and confidence retention; cannot show that replay "prevents forgetting" |

## A. Hex maze

Supported: the 50% is two lights and two forelimbs, for every finder and both pose models. The lights are
not hiding a problem: the 5% allowance is used up by the 97 frames with a blank LED (wrong at threshold
-inf: 4.1 to 4.6%, of which 4.0 are the blanks), so "at 5% wrong" is "no threshold at all" there, but at 1%
wrong the lights are still 97.0 to 98.4% usable with thresholds 0.55 to 0.81 (`a2.py`).

Not shown: "because they have few labels".

- The count is wrong for what the models trained on. Of the "about 270 in all the other rooms", about 245
  are in excluded frames (linear track 210, home box 28 to 36, sleep box 9) that no model trains on.
  `final_both` saw 20 left and 17 right forelimb labels (35 and 28 training entries), all fork maze;
  `without_hexmaze` 62 and 45 entries; `release` 361 and 344 (`a.py`, `ann.py`).
- The errors are a constant offset, not scatter. `final_both`'s forelimbs are 0.10 to 0.25 body lengths from
  the label in 75 and 80% of frames (median 0.17 and 0.19; over 0.25 in only 13 and 18%). The mean offset
  is 0.17 and 0.19 toward the LEDs and 0.04 and 0.05 outward (SD 0.07); with that one vector removed, 76 and
  84% are within a tenth, against 12 and 3% as scored. The predicted left-right separation is 0.27 body
  lengths, the labelled 0.18 (`a3.py`). So the model has a forelimb point and places it consistently, a
  fifth of a body length headward of where the hex-maze labeller puts it.
- Strongest alternative: the hex maze marks a different place (paw against shoulder or elbow) than the 20
  fork-maze frames the model learned from. Few labels may be why one project's convention wins; it is not
  what the scores show.
- Cheapest check: overlay label and prediction on 20 hex-maze frames beside the 20 fork-maze training
  frames with forelimb labels. No training, no GPU.

## B. Fork track 77.0 to 81.3

- The caveat in the notes names the wrong differences. `run.json` and `pytorch_config.yaml` of `final_both`
  and `without_fork-track` are identical in recipe (`tail_room`, `vary`, `repeat_added 10`, `mirror`,
  `scene`, schedule: all the same). They differ only in the training set (`every_split`: +741 validation,
  +1,357 new-animal, +2,140 maze, +2,450 hex-maze frames) and therefore in steps (31,358 against 23,297
  entries an epoch, 35% more gradient steps at any epoch).
- Seed spread, which the notes do not quantify: `final_both` seed 0 against seed 1 on 600 fork-track frames
  behind one finder (`b1.py`, from `runs/hip_confidence/final_both{,_seed1}-30+release/fork-track.parquet`,
  scored as `rig_points.py` does): all points 78.2 and 74.3; nose 62.9 and 31.5; tail base 81.5 and 76.1;
  back 80.8 and 72.8; green light 87.4 and 91.0; red 91.9 and 89.9. Maze: all 90.5 and 87.8, tail base 88.4
  and 79.9.
- So +4.3 overall is one seed difference (3.9), nose +22 is inside the nose's seed spread (31; three rats
  carry the nose), tail base +6.7 is inside 5 to 8. Only the lights (+5 and +6 against 2 to 4) lean beyond
  it. A paired bootstrap over rats and videos gives +4.3 [0.9, 7.6], but that is frame sampling, not seeds.
- Cheapest check: score `final_both_seed1` behind the `without_fork-track` finder on the full fork-track
  set (inference only), then a second seed of `without_fork-track` if the claim matters.

## C. "Forgotten" unlabelled points

What holds: in fork-track, maze and the same projects' sleep-box frames, models trained on such frames end
with much lower hip heatmap peaks than `final_both`. Medians say it better than "share at 0.5", because the
distribution sits on the cut (release, maze, epoch 30: median 0.44, quartiles 0.32 and 0.56), so a median
move of 0.48, 0.60, 0.44 reads as 44, 75, 37% (`c1.py`):

| Frames | Model | 6 | 12 | 18 | 24 | 30 |
| --- | --- | --- | --- | --- | --- | --- |
| maze | `final_both` | 0.83 | 0.84 | 0.83 | 0.85 | 0.86 (seed 1: 0.79) |
| maze | `without_maze` | 0.81 | 0.75 | 0.74 | 0.57 | 0.60 |
| maze | `release` | 0.75 | 0.71 | 0.48 | 0.60 | 0.44 |
| fork-track | `without_fork-track` | 0.78 | | 0.62 | 0.51 | 0.52 (`final_both` 0.81, seed 1 0.69) |
| fork-track | `release` | 0.73 | | 0.51 | 0.64 | 0.54 |
| sleep box, back scheme | `final_both` | 0.69 | 0.62 | 0.62 | 0.57 | 0.56 (seed 1: 0.51) |
| sleep box, back scheme | `release` | 0.64 | 0.68 | | | 0.47 |
| hexmaze | `release` | 0.81 | | 0.86 | 0.86 | 0.89 |

Left hip; the right hip is the same within 0.07. 0.75 to 0.44 is well beyond the one seed difference
available (0.07 to 0.12) and the 0.12 bounce between snapshots.

What does not hold:

1. **It is not "a point that a group of frames never labels".** Frames the same models trained on, with hips
   never labelled and no back point either, keep their hips (`c5.py`, `c7.py`; median hip confidence at
   epoch 30, `without_fork-track` then `final_both`, which did not train on these frames): haight-left
   (199 frames) 0.91, 0.91 against 0.87, 0.91; haight-right (302) 0.93, 0.93 against 0.89, 0.94; sleep box
   with lights only (129) 0.76, 0.83 against 0.77, 0.82; home box (50) 0.70 against 0.44. The hex maze
   (2,450 training frames, no hips) rises from 0.81 to 0.89 in `release`. The notes call the hex maze "a
   tenth of the frames"; it has 2,450 against 2,140 (maze) and 2,588 (fork track). Three quarters of all
   training entries lack hip labels (17,273 of 23,297 in `final_both`). The loss is confined to the frames
   labelled lights + head + back + tail base, all from one family of projects (same lab, 2026, 12 rats, two
   whole-room rigs and their sleep box).
2. **It is not "points" either.** In those frames, of the points nobody labels, only the hips (and the
   70-label hindlimbs) fall. Ears, nose, tail tip, hood base, spine1 rise or hold (`c2.py`; release, maze,
   epoch 6 to 30: earL 0.53 to 0.64, nose 0.38 to 0.44, tailTip 0.54 to 0.76, hoodBase 0.87 to 0.92). The
   "lower spine stays at 95 to 100" is not a control: predicted `spine2` and `back` coincide (median body-frame
   position 0.65, +0.02 for both, every rig and epoch; `c3.py`), so spine2 is in effect labelled there.
3. **Dose-response is three models and fails in one of two rigs.** Maze: 0.86, 0.60, 0.44 for 2,637, 5,310,
   7,443 back-scheme training frames. Fork track: `release` (7,443, trained on the rig) 0.54 and 0.53,
   `without_fork-track` (4,870, never saw it) 0.52 and 0.45: no order. Sleep box: `release` 0.47, 0.51 is
   within 0.05 of `final_both`'s two seeds (0.56, 0.56 and 0.51, 0.56); the table's "39, 52 against 71, 73"
   omits that seed 1 is 51, 67.
4. **"Spreads to a similar unseen rig"** rests on two models, one seed each, against a seed spread that is
   large per rat: `final_both` seed 1 gives fork-track medians of 0.53 to 0.77 by rat (caius 0.56, james
   0.56, quil 0.53) against 0.80 to 0.85 for seed 0, with no whole-room training at all (`c6.py`);
   `without_fork-track` at 30 gives 0.41 to 0.57. Direction supported, size about 1.5 to 2 seed
   differences. And `final_both` trained on 2,637 sleep-box back-scheme frames of these very rats without
   losing anything in the maze or fork track, so "spreads" is not general either.
5. **"Forgotten" and the replay analogy.** The head is initialised fresh (`with_decoder: false`, `weight_init:
   normal`), so no hip read-out is inherited from SuperAnimal; at epoch 6 the hips in these frames are
   generalisation from hip-labelled projects, which later weakens in one family of frames. Confidence is a
   regressed heatmap height clipped to 0 to 1 (`apply_sigmoid: false`), not a probability; 0.5 has no
   special status. Not a rat effect: every rat falls alike, including maze rats `without_maze` never saw.
6. **Snapshots and schedule.** Epochs differ in steps between models (release epoch 6 = `final_both` epoch 9.3).
   Snapshots 6 to 24 are taken at lr 1e-4 and bounce (release 0.48, 0.60); only epoch 30 follows the low-rate
   epochs (25 to 30), during which `release` fell 0.60 to 0.44 on its own training frames while the two
   left-out models stayed flat on unseen ones. The step is not the cause of the decline (it starts by epoch
   18) but epoch 30 is not comparable in kind with the others.

Strongest alternative: an interaction specific to the back/head labelling scheme (or to those cameras),
not ignored points drifting. Cheapest check: `point_confidence.py` for `release` at epochs 6 to 30 on (a)
sleep-box frames labelled with lights only, (b) fork-maze frames without hip labels (6,641 exist). If hips
hold there, as they do at epoch 30 above, withdraw the general statement. Inference only, minutes.

## D. Confidence against position; "epoch 6 has the best hips"

Per-label paired comparisons against the agreed Claude labels (`d1.py`, `d2.py`, `g2.py`; hips of fork track
and maze, 92 labels in 49 frames of 5 rats; right = within 0.10 body length):

| Comparison | Right | Discordant | Exact McNemar | Mean change in error, Wilcoxon |
| --- | --- | --- | --- | --- |
| `release` 6 against 30, fork track | 34 and 23 of 45 | 12 and 1 | 0.003 | +0.055, p < 0.0001 |
| `release` 6 against 30, maze | 45 and 37 of 47 | 9 and 1 | 0.02 | +0.015, p = 0.007 |
| `release` 6 against 12, maze | 45 and 38 of 47 | 8 and 1 | 0.04 | +0.012, p = 0.01 |
| `release` 30 against `final_both`, both rigs | 60 and 71 of 92 | 4 and 15 | 0.02 | |
| `release` 6 against `final_both`, both rigs | 79 and 71 of 92 | 9 and 1 | 0.02 | fork +0.013 (p = 0.005), maze +0.003 (p = 0.87) |
| left-out models 6 against 30, own rig, both | 71 and 61 of 92 | 14 and 4 | 0.03 | +0.013 each (p = 0.0015, 0.015) |
| left-out models at 6 against `final_both`, same finder | 71 and 70 of 92 | 5 and 4 | 1.0 | |

Hips in one frame and frames of one rat are not independent, so read the p values as generous; by frame
the release 6-against-30 sign test is 19 better, 2 worse (p = 0.0002).

- **"Mostly confidence" needs a second half.** Position degrades as well, in every model, by 0.01 to 0.05
  body length on average; the hip separation shrinks about 10% (0.31 to 0.28 of the LED-to-tail-base
  distance in the maze, 0.34 to 0.29 for `without_fork-track`; `final_both` 0.29 to 0.32; `c3.py`). The log's
  "about as often in the right place" (12:47) is contradicted: 60 against 71 of 92. Small shifts count
  because the models sit on the criterion: fork-track hips are 0.05 to 0.08 body length headward of the
  Claude labels in every model (SD 0.04 to 0.07; `d2.py`), so 14 to 17 of 23 is a knife-edge count. At 0.15
  the same comparison is 44 against 38 of 45, at 0.20 it is 45 against 42.
- **"Best hips of any model" is the model that trained on those 80 frames.** `release` saw all 80 scored
  images (other points labelled); the fair epoch-6 models, with the rig left out, score 71 of 92, the same
  as `final_both` (70 or 71). There is no epoch-6 advantage in an unseen rig. It is also the best of about
  ten snapshots compared, with exact 95% ranges of 0.52 to 0.90 for 17 of 23 and 0.27 to 0.69 for 11 of 23.
- **The yardstick.** Fair for gross errors, not at 0.10: the labellers agree with each other to a median of
  0.034 and 0.046, but nothing ties their hip to the human convention the models learned, and the
  fork-track offset above is as likely theirs as the model's. Confidence does not mark the wrong hips in
  the fork track for any model trained there or nearby (AUC 0.43 to 0.53; `final_both` gives 0.75 behind the
  release finder and 0.53 behind the other, so that is not firm either), so "sure of every one" at epoch 6
  is not a virtue: a quarter of those are over 0.10 off.
- Cheapest check: have the same two blind labellers do 30 to 40 frames from rigs where people labelled hips
  (fork maze, haight-right, sleep box) and measure the offset. About 1.2 million tokens, no GPU.

## E. Finder: variation and epochs

- Supported: variation helps at 10 epochs on the fork track. It survives removing oversized boxes (a box over
  a quarter of the frame "holds the rat" cheaply): rat found in a box under that size 78.5 and 76.8 with
  variation against 58.3 and 60.5 plain; usable 64.3 and 62.0 against 53.3 and 48.5 (`e1.py`). Two seeds, one rig.
- "30 epochs lose it" is one run. In its favour: it is not one rat or video. All seven rats fall (aro 86 to 48,
  james 84 to 43, peter 88 to 65, caius 98 to 84, embry 98 to 81, marcus 93 to 70, quil 97 to 81) and 39 of
  51 videos fall by more than 10 points, none rises; four consecutive snapshots stay low; the maze's worst
  rat dips too (95 to 83 at epoch 12). Against: the three "good" values come from three runs, the "bad" from
  one, and runs with the same seed are not repeats (training loss differs from epoch 1: 0.0773 against 0.0686
  for `finder_vary` and `finder_vary_30`). Run-to-run spread here may well exceed 7 points: `room` against
  the two plain seeds is 55.9 against 75.8 and 68.5 (296 frames apart, as the notes say).
- The fall is between epochs 6 and 12 at constant lr 1e-4, so it is not the schedule's length as such. Nor is
  it "fitting harder": the 10-epoch run ends at training loss 0.032 and finds 91%; the 30-epoch run at epoch
  12 has 0.033 and finds 73%.
- **"At 30 epochs variation no longer helps" is wrong in kind.** It reads rat found (67.4 against 70.4), but
  26.5% of the plain finder's boxes at epoch 30 cover over a quarter of the frame, against 6.4% with
  variation. In boxes under that size the rat is found in 64.8 against 52.8%, and usable points are 51.3
  against 46.5. The plain finder at epoch 6 is the extreme: 67% oversized boxes, median side 355 px, found
  62.5 but usable 31.9. Rat found is not the same quantity across these runs.
- The epoch was chosen on the test rig's own score; "10 epochs or fewer" is a description, not a recipe.
- Cheapest check: score the saved epochs 2, 4, 6, 8 of `finder_vary` and `finder_vary_seed1` (snapshots are
  on disk; inference only) to see how much one run moves; then one more seed of `finder_vary_30`.

## F. Epoch 12 of the released pose model

- "Under a point" is `final_both` on the validation split: 3 rats, 3,882 points. Paired bootstrap of epoch
  12 minus epoch 30 over rats and videos: -1.1 points [-3.5, +0.9]; at 1% wrong 85.0 against 86.3 (`f1.py`,
  reproduces `summary.csv`).
- The mean hides the hard points (usable at 5% wrong, epoch 12 then 30): tail tip 55.6, 63.7; nose 56.8, 63.5
  (74 labels); tail middle 77.3, 82.2; left ear 89.4, 91.9. It is offset by spine1 81.1, 77.2 and spine2 85.2,
  80.9, which bounce 10 points between snapshots (spine2: 75, 85, 75, 85, 81).
- It is another model. `release` has 54% more steps an epoch, so its epoch 12 is `final_both`'s epoch 18.5 in
  steps; and no held-out frame exists for `release`. On its own training frames it is still fitting: fork
  track, maze, hex maze 96.3, 97.0, 96.9 at epoch 12 against 98.1, 98.0, 98.0 at 30.
- Epoch 12 is a snapshot at the high learning rate; every model so far was used after the low-rate epochs.
- "Keeps most of the hips": the confidence, yes (sure of 42 of 45 and 47 of 47). The maze positions are
  already at the epoch-30 level by epoch 12 (38 of 47; 45 at epoch 6, 37 at 30).
- "Nothing is gained after epoch 6" on an unseen rig: fair as "no change beyond a seed difference"
  (82.3, 80.9, 79.7, 81.3; seeds differ by about 4).
- Circular: the epoch would be chosen on the fork track and maze, which are the released model's training
  rigs and the only place its hips were ever looked at. Nothing untouched is left to confirm it.
- Cheapest check: score `final_both` epoch 12 on the new-animal test frames by point (inference only), and
  state the tail-tip cost next to the hip gain before calling epoch 12 a candidate.

## G. The replay test

What it can show: whether training on 212,278 of the model's own epoch-6 points costs anything on the fork
track's labelled points, and whether hip confidence there stays up. What it cannot show: that "replay
prevents forgetting".

1. **The read-out is trained in.** Replay fills hips in 2,101 maze and about 3,900 sleep-box frames with
   full-height targets. High hip confidence in the fork track afterwards is the expected result of
   supervising hips in the sister rig, whatever caused the loss. Only a fall would be informative.
2. **The premise is narrower than the treatment.** Per C, hips are lost only in back/head-scheme frames
   (about 4,800 in this run). The run fills 12 points in 24,610 frames; model answers outnumber labels 5.8 to
   1 for hips and 9 to 14 to 1 for ears, hood base and spines (`g1.py`). The 1,000-label rule was justified by
   "40 to 1"; 10 to 1 passed. Any change in labelled points cannot be assigned to the hips.
3. **Position cannot be resolved.** The control's own loss on the fork track is 28 to 23 of 45 (McNemar
   p = 0.23). Use the paired continuous error (control 6 to 30: +0.013 body length, Wilcoxon p = 0.0015), not
   counts at 0.10.
4. **It teaches confidence where confidence carries no information.** At epoch 6 the fork-track hip confidence
   does not separate right from wrong (AUC 0.53) and the model is at 0.6 or more on 49 of 100 points people
   marked hidden in its own training frames, and on 3 of 3 hips both Claude labellers called hidden. Replay
   will teach such points as present.
5. **One run against one run**, and the same seed does not reproduce a run. Noise floor from `final_both`'s
   two seeds: 4 points overall, 31 on the nose, 5 to 8 on the tail base, 0.12 in median hip confidence.
6. **No held-out people's hips.** `without_fork-track` trained on every split, so the only frames it has not
   seen have no human hip labels.

The fills themselves look sound where they can be checked: against the Claude labels in the maze, 47 of 47
hips filled, 42 within 0.10, none over 0.25; hex maze 33 of 44 within 0.10; tail tips are filled only where
right (15 of 15) (`g1.py`).

What each outcome would mean:

- Confidence holds, paired error no worse than control at epoch 6, labelled points within 4 of 81.3:
  supervising hips in the sister rig is enough to keep them. It does not show the mechanism, and it does not
  separate replay from early stopping.
- Confidence holds, error as at control epoch 30: replay cemented confidence without position. Worse than
  the control for a user who thresholds.
- Confidence falls anyway: the loss is not from missing supervision in training frames; replay is not the
  remedy for a new rig.
- Labelled points down by more than 4 (nose: more than 30): a cost, cause unassigned among 12 filled points.

Read-outs that need no new training and make the result interpretable (write the criteria down before
scoring):

- Already available and should be cited with the result: hips unlabelled in LED-only frames are not lost
  (C.1). This changes what a positive result means.
- In the replay run, the points it did not fill (nose, forelimbs, hindlimbs, side LEDs) as untreated
  comparisons, and hips on frames it did not fill (epoch-6 confidence under 0.6).
- Control and replay at epoch 12 as well (`snapshot-012.pt` exists; the control was never scored there).
- Hips in the maze against its 47 Claude labels for both runs (the control was scored only on the fork track).
- Paired continuous error and AUC of confidence against correctness, beside the counts.
- `final_both_seed1` behind the `without_fork-track` finder, as the noise floor on the same frames.
- Replay at 30 against control at 6 and at 12: the practical rival is stopping early, not the control at 30.

## Statements to reword or withdraw, most important first

1. Notes, section title and bullets: "Points nobody labelled in a rig are forgotten during training"; "Every
   model starts sure of the hips there (epoch 6) and loses them as training goes on, more the more such
   frames it trains on; the loss carries to a similar rig it never saw." Reword to the hips, in frames of the
   lights + head + back + tail base scheme; say that frames trained with hips unlabelled under other schemes
   (hex maze, both haight rooms, LED-only sleep box) keep them; drop "more the more" (fails on the fork
   track); give medians and `final_both`'s second seed in the table.
2. Notes: "It is mostly the confidence." and log 12:47: "the hips are about as often in the right place ...,
   so it is the confidence that falls". Position degrades too (79 to 60 of 92 right, epoch 6 to 30; 60 against
   71 for `final_both`). Say both, with sizes.
3. Notes: "epoch 6 of the released model has the best hips of any model"; log: "So the released model had the
   hips early and lost them." Add that it trained on those frames and that a model at epoch 6 that had not
   (71 of 92) equals `final_both` (70 of 92).
4. Notes: "At 30 epochs variation no longer helps there." Withdraw: usable 51.3 against 46.5, found in a
   normal-sized box 64.8 against 52.8. Also the section title "Longer training does not help in a rig the
   model has not seen" and "For the finder that argues for variation with 10 epochs or fewer": one 30-epoch
   run each.
5. Log 14:52: "stopping the pose model near epoch 12 would keep most of the hips at under a point's cost in
   known rigs"; notes: "known rigs need about 12 epochs". State: 3 validation rats, -1.1 [-3.5, +0.9], tail
   tip -8, nose -7, measured on a model whose epochs are a third shorter in steps than the released one's, and
   maze hip positions already lost by 12.
6. Notes: "The forelimbs have 299 labelled frames in that rig and about 270 in all the other rooms of the
   dataset, so the model has hardly learned them"; log 12:42 likewise. The scored model trained on 20 and
   17; and the misses are a constant 0.17 to 0.19 body-length offset, which reads as another convention.
7. Notes: "Fork track: lights 95 from 90, tail base 87 from 80, nose 70 from 48. ... the new one also trained
   ... with `--tail-room --vary --repeat-added 10`"; log 12:31 likewise. Those options are the same in both
   runs; the difference is the training set and 35% more steps. Add the seed spread (3.9 overall, 31 nose)
   and drop the nose.
8. Log, the deeper look: "The hex maze (one rat, another labelling scheme, a tenth of the frames) is
   unaffected." It has 2,450 training frames, as many as either affected rig. It is the counter-example, not
   an exception.
9. Notes: "The lower spine, also unlabelled there, stays at 95 to 100" (log 12:47). `spine2` coincides with
   the labelled `back` point, so it is not an unlabelled comparison.

## Limits of this review

No inference was run, so every check uses frames already predicted. Seed spread comes from one pair of
seeds of one recipe. The scheme-against-camera question in C is not separable with stored data: every
back-scheme frame comes from the same family of projects. The Claude labels are the only hip reference in
these rigs and are themselves unvalidated for hips.

## Appendix: what each script does

- `a.py`, `ann.py`: placed labels by point, rig and split from `data-final`; labels per point in each
  run's `pose/annotations/train.json` (visibility 2, 0, -1).
- `a2.py`: `score_run` + `common_points` on `runs/rig_points/*/hexmaze`, per point: threshold, wrong rate
  and usable at 5% and 1%; error quartiles; share within 0.10, 0.10 to 0.25, over 0.25.
- `a3.py`: prediction minus label for hex-maze forelimbs in a frame whose axis runs from the labelled
  forelimb midpoint to the LED midpoint; mean vector, and error after removing it.
- `b1.py`: per-point usable at 5% for `final_both` against `without_fork-track` behind the same finder,
  `metrics.bootstrap` difference; the same scoring on the 600-frame files of `runs/hip_confidence` for the
  two seeds of `final_both`.
- `c1.py`, `c2.py`: median, quartiles and share at 0.5 of confidence for every point, model, epoch and frame
  set in `runs/hip_confidence`.
- `c3.py`: hip, back and spine2 positions in a body frame (tail base to LED midpoint, from `final_both`
  epoch 30) by model and epoch; hip separation.
- `c4.py`, `c5.py`, `c7.py`: frames by labelling scheme (back without hips, hips without back, neither);
  hip confidence by scheme in every `runs/rig_points/*/RIG/predictions.parquet`; membership of those frames
  in each run's training entries.
- `c6.py`: median hip confidence by rat.
- `d1.py`, `d2.py`, `g2.py`: agreed Claude labels as in `score_models.py`, per-label error for 14 runs; exact
  McNemar and sign tests, Wilcoxon on paired errors, counts at 0.10, 0.15, 0.20; offset of model from label
  along and across the body axis; AUC of confidence for right against wrong.
- `e1.py`: per finder run on fork track and maze: rat found by rat and by video, box side, share of boxes
  over a quarter of the frame, rat found in boxes under that size.
- `f1.py`: validation predictions of `final_both` at pose epochs 6 to 30, by point; paired bootstrap 12
  against 30.
- `g1.py`: `replay_points` on `runs/replay/without_fork-track-6.parquet`: fills by point and rig against real
  labels; fills against the Claude labels; fills on points marked hidden.
