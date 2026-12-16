# Baselines

What tracking quality the lab can get without a shared model. A shared model is worth using
only where it beats these numbers.

**Usable** is the percentage of labelled points the model finds within a tenth of a body length,
with the confidence threshold set so that at most 5% of points are badly wrong (more than a
quarter of a body length off). The number in brackets allows only 1%. Keypoints with fewer than 20
points are left out. With about 100 points, one
or two mistakes decide the 1% figure, so read the two together. The threshold is chosen on the
scored frames for every model, so all of these are slightly optimistic.

## Existing lab models on rats they were not trained on

| Model | Tested on | Green LED | Red LED | Tail base |
| --- | --- | --- | --- | --- |
| `rs50_run` | same rig, 3 fork-maze rats | 100 (100) | 100 (100) | 98 (98) |
| `peter_fork` | same rig, 6 Fork-Track rats | 97 (97) | 95 (95) | 85 (81) |
| `rs50_run` | 7 Fork-Track rats | 62 (58) | 25 (13) | 37 (21) |
| `peter_fork` | 3 fork-maze rats | 99 (99) | 100 (100) | 4 (2) |

They work on a new rat in the same rig. Elsewhere the LEDs are sometimes fine, and the tail base
usually is not. Untrained SuperAnimal-TopViewMouse finds the right animal in 4-6% of frames.

## New rats: reuse a lab model, or label frames and train one

Every model in a row is scored on the same frames, from videos that supplied no training frames.
Per-rat numbers are means of three runs that differ in the frames picked. "Best lab model" is
picked on these same frames, so it flatters the lab models.

| Rat, rig | Keypoint | Points | Best lab model | 10 frames | 50 frames | All frames |
| --- | --- | --- | --- | --- | --- | --- |
| `mango` sleep-box | greenLED | 123 | 70 (70) `ihka_sleep` | 99 (99) | 99 (99) | - |
| `mango` sleep-box | redLED | 123 | 93 (93) `ihka_sleep` | 99 (91) | 99 (99) | - |
| `sc137` haight-right | greenLED | 37 | 100 (100) `rs45_sleep` | 98 (98) | 100 (100) | 99 (99) |
| `sc137` haight-right | hindJointL | 34 | 62 (62) `ihka_run` | 50 (43) | 79 (75) | 85 (81) |
| `sc137` haight-right | hindJointR | 34 | 62 (53) `ihka_run` | 49 (42) | 78 (65) | 90 (90) |
| `sc137` haight-right | hoodBase | 39 | 82 (82) `ihka_run` | 54 (53) | 78 (78) | 89 (89) |
| `sc137` haight-right | redLED | 40 | 100 (100) `allruns` | 100 (100) | 100 (100) | 100 (100) |
| `sc137` haight-right | tailBase | 39 | 41 (33) `allruns` | 32 (27) | 53 (40) | 56 (47) |
| `sc137` sleep-box | greenLED | 75 | 100 (100) `ihka_sleep` | 100 (100) | 100 (100) | 100 (100) |
| `sc137` sleep-box | hindJointL | 69 | 93 (93) `ihka_sleep` | 49 (42) | 89 (79) | 96 (92) |
| `sc137` sleep-box | hindJointR | 60 | 85 (82) `ihka_sleep` | 26 (11) | 78 (58) | 86 (81) |
| `sc137` sleep-box | hoodBase | 67 | 76 (76) `ihka_sleep` | 47 (31) | 76 (70) | 82 (78) |
| `sc137` sleep-box | redLED | 73 | 100 (100) `ihka_sleep` | 100 (100) | 99 (99) | 100 (100) |
| `sc137` sleep-box | tailBase | 60 | 70 (42) `ihka_sleep` | 4 (4) | 33 (21) | 48 (30) |
| `sc157` haight-right | greenLED | 100 | 100 (100) `ihka_run` | 100 (100) | 100 (100) | 100 (100) |
| `sc157` haight-right | hoodBase | 95 | 72 (72) `ihka_run` | 68 (56) | 86 (86) | 93 (93) |
| `sc157` haight-right | redLED | 99 | 100 (100) `ihka_run` | 99 (99) | 99 (99) | 100 (100) |
| `sc157` home-box | greenLED | 48 | 92 (40) `peter_fork` | 0 (0) | 0 (0) | 32 (0) |
| `sc157` home-box | hoodBase | 40 | 5 (0) `ihka_run` | 14 (12) | 48 (24) | 61 (52) |
| `sc157` home-box | redLED | 49 | 33 (31) `rs45_sleep` | 38 (0) | 60 (0) | 91 (0) |
| `sc157` home-box | tailBase | 39 | 3 (3) `superanimal` | 3 (2) | 10 (9) | 15 (10) |

"All frames" is 95 for `sc137` and 84 for `sc157`. `mango` has 49, shown under 50 frames, and no
tail labels in its training videos.

`tailMid` and `tailTip` are not in the table. They are the worst points: with all frames, 33 and 10
for `sc137` in haight-right, 59 and 35 in its sleep box, and 1 and 1 for `sc157` in its home box.

- Ten frames are enough for the LEDs in a maze or sleep box.
- The tail base is still poor with every available frame.
- In the home box, models take LED reflections on the wall for the LED.

Per-rat models are DeepLabCut 3's default ResNet-50 trained for 10,000 steps. Training length,
learning rate and blank-label handling were compared on `rs45`, a validation rat. They changed the
mean over 11 keypoints by 5 points or less, and going from 10 to 50 frames changed it by about 20.

## Known limits

- Three rats, so only large differences mean anything. All `mango` test frames are one video.
- `sc157` has no body length of its own in haight-right, so other rats on the same camera supply it.
- `sc137`'s 50-frame and all-frame models were trained with one swapped LED label, since corrected.
- `toby`'s body length was measured by eye. The hex maze is only that rat, so report it separately.

## Reproduce

1. List the held-out frames:

   ```bash
   uv run python -c "
   import pandas as pd
   images = pd.read_parquet('data/images.parquet')
   held_out = images[images.split.isin(['val', 'test_new_rig', 'test_new_animal'])]
   held_out[['image_id', 'path']].to_csv('runs/held_out.csv', index=False)"
   ```

2. Run each lab model in an environment that has DeepLabCut with TensorFlow. We used the conda
   environment `spyglass-dlc` (DeepLabCut 3.0.0rc10, Python 3.10). The scoring needs both files:

   ```bash
   python scripts/predict_tf.py PROJECT runs/held_out.csv runs/NAME/raw.csv
   echo PROJECT > runs/NAME/source.txt
   ```

   | NAME | PROJECT, without its scorer |
   | --- | --- |
   | `allruns` | `allRuns-…-2023-12-08` |
   | `ihka_run` | `IHKA_run_SA-…-2025-10-22` |
   | `ihka_sleep` | `IHKA_sleep_SA-…-2025-12-01` |
   | `peter_fork` | `fork-maze_Peter-…-2026-11-13` |
   | `rs45_sleep` | `RS4520250729_sleep-…-2025-09-03` |
   | `rs50_run` | `RS5020251121_run-…-2025-12-26` |

   The script takes the newest snapshot, which was `snapshot-1030000` for all six.

3. Run SuperAnimal on a GPU:

   ```bash
   uv run python -c "
   import pandas as pd
   from rat_pose.predict import run_superanimal
   table = run_superanimal(pd.read_csv('runs/held_out.csv'), 'cuda:0')
   table.to_parquet('runs/superanimal/predictions.parquet')"
   ```

4. Train the one-rat models, about 40 minutes for each 10-frame run. The table uses seeds 0, 1 and 2 of
   10, 50 and 100 frames for `sc137` and `sc157`, and of 10 and 50 for `mango`. 100 is more than either
   rat has, so it means all.

   ```bash
   uv run scripts/train_one_animal.py sc137 --frames 10 --seed 0
   ```

5. Score everything: `uv run scripts/score_baselines.py`. The comparison of settings on `rs45` is the same
   command with `rs45` added. The differences quoted above use its `usable` column, which allows 1% wrong.
