# Review of the numbers behind the 2026-12-19 findings

Independent recomputation from the stored files, CPU only, nothing in the repository or `runs/` changed.
Scope: `docs/notes.md` "The same scores point by point" to "Body points in the three test rigs", and
`records/log.md` 2026-12-19 from "Result 12:31" on.

Scripts (reviewer's own, in `/tmp/review-numbers/`, a session
folder that a reboot can clear): `common.py` (a brute-force usable-at-5%-wrong that does not call
`match_rate_at_wrong`), `claims_scores.py`, `indep.py`, `claim3.py`, `claim4.py`, `claim5.py`,
`claim7val.py`, `claim8.py`, `claim8b.py`, `extra.py`, `extra2.py`, `fixed05.py`. Each was run as
`cd /path/to/rat-pose && OMP_NUM_THREADS=8 PYTHONPATH=src nice .venv/bin/python SCRIPT`.

## Verdict per claim

| # | Claim | Verdict | Script |
| --- | --- | --- | --- |
| 1 | Hex maze 50% = two lights at 98 to 99, two forelimbs at 1 to 4 | REPRODUCED for the three rows of the table (lights 98.4 to 99.2, forelimbs 1.3 to 4.3). Over all 17 pairs with `final_both`: pooled 49.6 to 50.9, lights 96.1 to 99.2, forelimbs 0.7 to 4.7 | `claims_scores.py` |
| 1 | Forelimbs: 299 labelled frames in the hex maze | REPRODUCED (299 left, 299 right) | inline count on `points` |
| 1 | "about 270 in all other rooms" | DIFFERS in what it means, see defect 1. 271 left and 272 right labels are in other named rooms, but 247 and 253 of them are in split `excluded`. `final_both` trained on 20 left and 17 right | inline count |
| 2 | Fork track 81.3 against 77.0 and every by-point figure; maze 89.7 against 88.5; hex maze 50.2 against 50.8 | REPRODUCED (81.27, 77.0; 95.0, 95.3, 87.1, 80.4, 59.3, 70.2; 90.0, 89.2, 80.4, 79.5, 57.2, 47.6; 89.72, 88.54; 50.21, 50.79) | `claims_scores.py` |
| 3 | Hip confidence shares, every cell listed | REPRODUCED, all within rounding (for example `release` maze 98.7/96.8, 92.5/92.2, 44.2/45.2, 75.2/69.8, 37.0/29.8) | `claim3.py` |
| 4 | Hip within 0.1 of `final_both`'s where `release` is under 0.5: maze 79 and 86, fork track 55 and 68 | REPRODUCED (79.1, 85.7; 55.1, 67.8; n = 1243, 1447, 860, 900) | `claim4.py` |
| 5 | Hips right against the agreed labels, every count listed | REPRODUCED; the 162 per-rig rows of `models.csv` for the 9 runs I recomputed all match | `claim5.py` |
| 6 | Rat found on the fork track, 10-epoch and 30-epoch finders | REPRODUCED (75.8, 68.5, 91.1, 84.7; 62.5, 66.3, 68.9, 70.3, 70.4; 92.1, 72.9, 72.2, 69.0, 67.4) | `claims_scores.py` |
| 7 | Left-out rig by pose epoch; validation by epoch | REPRODUCED (82.3, 80.9, 79.7, 81.3; 89.4, 89.6, 89.7; 80.8, 85.5, 85.6, 86.4, 86.3). Maze epoch 24 is stored: 89.2 | `claims_scores.py`, `claim7val.py` |
| 8 | 24,841 frames; 212,278 points in 24,610 frames | REPRODUCED, also with an implementation of my own | `claim8.py` |
| 8 | "against 106,511 real placed labels in those frames" | DIFFERS: 106,178 in the 24,610 frames; 106,511 is the count in all 24,841 | `claim8b.py` |
| 8 | Sure answers within 0.1 in 91 to 99% by point | REPRODUCED for the 12 replayed points (90.9 tail middle to 99.6 spine1). Not replayed: right forelimb 82.5, nose 91.3 | `claim8.py` |

What was checked and found sound:

- `rig_points_by_point.py` scores the same frames as `rig_points.py`; its `all` rows equal `scores.csv` to 1e-14.
- `match_rate_at_wrong` does what its docstring says (mean over animals for each point, then over points);
  my brute-force version agrees to 3e-14 on all 69 run and rig pairs and all per-point rows. With one animal
  (hex maze) it is the plain mean over points of pooled rates.
- Errors recomputed from raw labels with my own body lengths match `score` on every row except the LEDs
  replaced by checked labels (72 rows in the fork track, 6 in the maze), as intended.
- Every `predictions.parquet` carries the snapshot its folder name claims (`model_id`).
- No test-rig frame is in any training set it is presented as a test for (`run.json` of each run; splits).
- `point_confidence.py`: the maze, fork-track and hex-maze samples are all `test_new_rig`; the
  `sleep-box-back` sample is 600 of 2,637 frames, all `train`, so `final_both` did train on them as stated.
  All models are scored on the same 600 frames (one distinct frame set per name). The 600-frame shares are
  within 3 points of the shares over all frames where both exist.
- Choosing the threshold on the frames scored costs nothing measurable overall: fitting it on half of each
  rat's videos and applying it to the other half gives 76.9 against 77.0 and 81.3 against 81.3 (fork track).
- Unlabelled points do get weight 0 (`heatmap_targets.py:193-195`; `targets_release_maze.csv` hips 300 of 300 ignored).
- `replay_points` equals an independent implementation; `to_coco(filled=)` leaves every box unchanged and
  changes only flags from -1 to 2 on the real training set; replay predictions sit in the training boxes
  (difference 0.0). The three tests pass.

## Defects and unsupported statements, ranked

1. **`docs/notes.md:458` "about 270 in all the other rooms" is the wrong count for the inference drawn from it.**
   The 271 left and 272 right forelimb labels in other named rooms are mostly in split `excluded` (247, 253),
   which no model trains on. `final_both` (split `train`) saw 20 left and 17 right forelimb labels; the
   every-split models 26 and 21 outside the hex maze. The dataset outside the hex maze has 906 and 875, of
   which 633 and 601 are in frames with no room. So the training exposure is overstated more than tenfold.
   The explanation "has hardly learned them" is also not what the errors look like: the prediction is displaced
   towards the LEDs in 97 and 98% of frames, median 0.15 body length; 75 and 80% of errors fall between 0.10
   and 0.25, 16% beyond. The model puts the forelimb 0.28 and 0.30 body lengths from the LED midpoint, the
   hex-maze labels are at 0.40 and 0.43, the 20 and 17 training labels at 0.30 and 0.36. A consistent
   offset from the hex-maze labelling is as good an explanation as too few labels; the data do not separate them.

2. **`docs/notes.md:512` "It is mostly the confidence" does not hold for position on the fork track, and is contradicted two lines later.**
   Against the agreed labels the released model's hips go from 34 of 45 right at epoch 6 to 23 of 45 at
   epoch 30 on the fork track (12 lost, 1 gained, sign test p = 0.003) and from 45 of 47 to 37 of 47 in the
   maze (9 lost, 1 gained, p = 0.02). At epoch 30 a hip under 0.5 is right as often as a sure one (fork
   track 16 of 29 against 7 of 16; maze 26 of 34 against 11 of 13). Where `release` is sure, its hip is
   within 0.1 of `final_both`'s in 94 to 97% of frames; where unsure, 55 and 68% on the fork track. Position
   is lost too. Also, claim 4 divides by the body length of each frame's prediction, which is 0.86 (maze)
   and 0.82 (fork track) of the length used for every other "tenth of a body length"; with the scoring
   length the figures are 87.5 and 89.8, 67.1 and 80.1. The write-up does not say which length it used.

3. **`docs/notes.md:514-516` "epoch 6 has the best hips of any model" and `:577` "stopping near epoch 12" outrun the counts.**
   Epoch 6 against `final_both`: 34 against 29 of 45 (6 and 1 discordant, p = 0.12) and 45 against 42 of 47
   (3 and 0, p = 0.25). Not separable. At epoch 12 the maze right hip is already 17 of 23 against 23 of 23
   at epoch 6 (6 lost, 0 gained, p = 0.03), the epoch-30 level (16); epoch 12 keeps the confidence, not that
   position. The labels are 9 frames each of 3 fork-track rats and 13 to 14 each of 2 maze rats.

4. **The hip table (`docs/notes.md:496-506`) pools frames, sits on its threshold, and its between-model reading is inside the seed spread.**
   - Pooled over frames, unlike every other figure. `release` at epoch 30 on the fork track, left hip, by rat:
     caius 8, james 10, quil 1, embry 55, aro 74, marcus 87, peter 91; mean over rats 46.6 against 53.3 pooled.
     Three rats lost the hips, four kept most. Two of the three rats with agreed labels are among the three.
   - The share at 0.5 magnifies a shift of a distribution centred near 0.5. `release` in the maze, median
     left-hip confidence at epochs 6 to 30: 0.75, 0.71, 0.48, 0.60, 0.44; share at 0.3 or more: 100, 99.7,
     83, 97, 78. The 44, 75, 37 sequence is that sensitivity.
   - `final_both_seed1` at epoch 30 gives 82/84 (maze), 72/76 (fork track), 51/67 (sleep box) against
     98/98, 94/95, 71/73 for seed 0: 14 to 22 points between seeds of a model that trained on neither rig.
     `without_maze` at 64/70 is that far from seed 1. "More the more such frames it trains on" and "carries
     to a similar rig it never saw" (`:510-511`) are one run per condition against that spread; only
     `release` (37/30) is clearly outside it. The fall within each run from epoch 6 is the solid part.

5. **`docs/notes.md:573` "Nothing is gained after epoch 6" is true of position, not of what a user gets at 0.5.**
   The thresholds this measure picks here are 0.00 to 0.39; in the maze 5% wrong is never reached, so the
   figure is the plain share within 0.1 body length. At a fixed 0.5 the fork track gives 71.0, 74.8, 75.3,
   77.5 at epochs 6, 18, 24, 30, all of it the nose (15, 45, 44, 52; the other five points 82.1 to 82.5);
   the maze 86.5, 88.0, 88.7, 88.2. Validation at 0.5: 77.0, 83.0, 83.3, 85.2, 84.9.

6. **`docs/notes.md:481` "nose 70 from 48" is mostly the threshold.**
   Within 0.1 with no threshold: 67.5 to 70.4. The jump comes from far-off answers (over 0.25: 18.1% to 9.9%)
   forcing a threshold of 0.38 on `final_both`. The nose is 696 labels in 3 of the 7 rats, and carries a
   sixth of the fork-track score; over half-splits of videos `final_both`'s nose ranges 37 to 67 (SD 9).
   The sign holds, the size does not. Same weighting in the hex maze: 598 forelimb labels (11% of the
   placed points) are half the score.

7. **Replay (`records/log.md:582`): the 91 to 99% is not measured where the points are filled.**
   It is on labelled points of training frames. On unlabelled hips, against the agreed labels, the same
   predictions are within 0.1 in 42 of 47 (maze) and 33 of 44 (hex maze); all 91 are at 0.6 or more, so
   all are filled, none beyond 0.25. Smaller mismatches: 106,511 is not "in the same frames" (106,178);
   455 of the 212,278 lie outside their box, so 211,823 are taught, and `scripts/train_shared.py:161`
   prints the count before that cut; 39 filled points are ones people placed but disagreed on
   (`disputed`), against the docstring's "where nobody labelled" (`src/rat_pose/train.py:140-173`).

8. **`records/scripts/rig_bodies/score_models.py:37-56`: the `all` row, the only one printed, counts labels with no prediction as wrong.**
   For a run scored in one rig, for example `without_fork-track+without_fork-track`, left hip: 14 of 68 with
   `no_prediction` 45, where the rig row says 14 of 23. No figure in the write-up uses an `all` row.

9. **Stored tables are overwritten by the last call.** `rig_points_by_point.py:45` and `score_models.py:55`
   write only the runs on the command line: `by_point.csv` has 17 runs and lacks `release*+release`, both
   30-epoch finders and `without_maze-24`, though the notes' by-point claims about them reproduce from the
   predictions. `point_confidence.py:44` and `rig_points.py` reuse a saved parquet without checking that it
   holds the frames or model asked for (it does today).

10. **Stale or loose text.** `docs/notes.md:573` maze epoch 24 "not run": stored, 89.2
    (`runs/rig_points/without_maze-24+without_maze/scores.csv`, 14:52). Blank cells of the hip table that
    are stored: `release` fork track epoch 18 52/51, 24 73/83; epoch 12 over all frames 93/91.
    `docs/notes.md:490-491` "sleep-box frames of the same rats ... 12 rats": 11 rats have fork-track or
    maze frames; the twelfth (l14, 150 sleep-box frames) has neither. `records/log.md` 12:47 (all 2,588
    frames: 56 and 56) and the notes table (600 frames: 53 and 54) give two figures for one quantity
    without saying so.

11. **Test gaps (`tests/test_coco.py:78`, `tests/test_train.py:156-190`).** No test that `to_coco` leaves a
    hidden point (flag 0) alone when `filled` names it; `free = inside & (flat[at, 2] != 2)` would pass.
    The label-count test passes whether or not hidden labels are counted (2 placed and 1 hidden against
    `enough=2`). `filled` with `tail_room=True`, the setting every run uses, is untested. `num_keypoints`
    (`src/rat_pose/coco.py:167`) is not raised for filled points.

## Not checked

- Anything that needs a model run: that the stored predictions are what the snapshots produce, the smoke
  test of the replay run, and `hip_targets.py` beyond its stored CSV.
- Whether the two Claude labellers' hips are right; only their agreement with each other.
