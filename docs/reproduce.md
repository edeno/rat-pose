# Repeat our results

The lab's recordings, images, labels and the trained weights are not public. With access to them, the
steps below give every result we report. Without them, the code, tests and records can still be read and
run on your own projects: copy `lab.example.yaml` to `lab.yaml` and fill it in.

Packages are pinned in `uv.lock`. Training ran on one NVIDIA A100 for each part. Seeds are fixed, but GPU
training is not exactly repeatable, so expect small differences in scores.

## Dataset

```bash
uv run --with "datajoint<0.15" scripts/fetch_epochs.py
uv run rat-pose build-dataset
uv run scripts/check_dataset.py      # what changed in the lab's projects since our build
```

Our builds are listed in [records/dataset.md](../records/dataset.md), and `data-final`, the newest one built from the
lab's projects, image by image in `records/dataset-images.csv`. When comparing with our runs:

- The runs up to `practice_vary_room384` had none of our own frames: empty `added_labels.csv` for them. They
  were also trained before 61 wrong names were corrected on 2026-12-16, 40 of them in 8 training frames.
- The later runs had 161, 205 or 296 of our frames. Some of those labels changed afterwards, so take
  `added_labels.csv` and `label_corrections.csv` from the commit in the run's settings.
- Datasets and models made with older point names can be used: the names are translated when they are read.

### The dataset of `shared-2`

`data-next` is `data-final` with the pictures of our own batches added. Use the two scripts and `left_out.csv`,
`label_corrections.csv` as they were at commit `23bfaef`: later corrections would change it. Checked on
2026-12-24: the second command gives the same `train_labels.csv` and `held_frames.csv`, byte for byte.

```bash
S=records/scripts/rig_bodies
PYTHONPATH=src python $S/extend_dataset.py data-final data-next bent-train spoke-train hard-clips dark-lights fan-train
PYTHONPATH=src python $S/haunch_labels.py next-01 opus-test-02 body-people body-rooms body-hex \
    bent-train spoke-train hard-clips hard-dataset dark-lights fan-train \
    data=data-next held=body-score-01,body-score-02 without=spine3,spine4
```

## Baselines

See [baselines.md](baselines.md#reproduce).

## Shared model

A finder finds the rat, then a pose model places the points. Add `CUDA_VISIBLE_DEVICES=N` in front of each
command to choose the GPU. Settings as recorded are in [records/runs](../records/runs/README.md).

| Run | Command after `uv run scripts/train_shared.py` |
| --- | --- |
| `first` | `first --part pose --epochs 30` and `first --part detector --epochs 10` |
| `room` | `room --part pose --epochs 30 --tail-room` and `room --part detector --epochs 10 --tail-room` |
| `room384` | `room384 --part pose --epochs 30 --tail-room --crop 384` |
| `imagenet` | `imagenet --part pose --epochs 30 --start imagenet` |
| `practice` | `practice --part pose --epochs 30 --practice` and `practice --part detector --epochs 10 --practice` |
| `practice_vary` | `practice_vary --part pose --epochs 30 --practice --vary` |
| `practice_imagenet` | `practice_imagenet --part pose --epochs 30 --practice --start imagenet` |
| `practice_room` | `practice_room --part detector --epochs 10 --practice --tail-room` |
| `practice_vary_room` | `practice_vary_room --part pose --epochs 30 --practice --vary --tail-room` |
| `practice_vary_room384` | `practice_vary_room384 --part pose --epochs 30 --practice --vary --tail-room --crop 384` |
| `added_none` | `added_none --data data-added --part pose --epochs 30 --vary --tail-room --without-added all`; `_seed1` with `--seed 1` |
| `added_without_a`, `_b` | also `--data data-added`, with `--repeat-added 10 --without-added RAT ...`; the rats are in `records/runs/` |
| `all205`, `all296` | `all296 --data data-296 --part pose --epochs 30 --vary --tail-room --repeat-added 10`; `data-205` for `all205` |
| `added296_without_a`, `_b` | as `all296` with `--without-added RAT ...` |
| `scene296` | `scripts/add_scene.py` first, then as `all296` with `--scene`; `records/scripts/scene/train.sh` |
| `practice_base296` | as `practice_vary_room` with `--data data-296 --repeat-added 10` |
| `practice_60`, `practice_mirror`, `practice_scene`, `practice_both` | as `practice_base296` with `--epochs 60`, `--mirror`, `--scene`, or `--scene --mirror` |
| `corrected296` | as `all296` with `--data data-final`; `records/scripts/label_check/train.sh` |
| `final_both` | as `corrected296` with `--scene --mirror` |
| `release` | as `final_both` with `--every-split`, and `release --part detector --epochs 10 --tail-room --data data-final --every-split`; needs the scene pictures of the test images |
| `next` | `next --data data-next --part pose --epochs 30 --vary --tail-room --repeat-added 10 --scene --mirror --every-split --standard --extra-labels runs/rig_bodies/next-01/train_labels.csv --without-frames runs/rig_bodies/next-01/held_frames.csv` |
| `next_finder` | `next_finder --data data-next --part detector --epochs 10 --vary --tail-room --repeat-added 5 --every-split --standard --head-rigs spoke-maze fan-maze`, with the same two tables of labels |

Each run from `scene296` on also has a `_seed1` with `--seed 1`.

`shared-2` is then `scripts/save_model.py next runs/models/shared-2 --pose 30 --finder-run next_finder --finder 10`,
and `shared-1` the same from `release` and `release`.

The number in a name says how many of our own frames the dataset had. From `added_none` on, runs are scored
with the finder of `room` (`--finder-run room`), and those that start with `practice` with `practice_room`.

Runs named `practice` leave four rigs out of training, to compare settings on rigs the model never saw.
`practice_vary_room` is the one the later models build on.

## Scores

`uv run scripts/choose_snapshot.py RUN --finder-run FINDER_RUN` predicts the validation frames with every
saved version and scores them. It takes about 5 minutes a version. Give it and `score_test.py` the `--data` that
the run was trained with, as recorded in `records/runs`: without it they read `data`, whose labels may differ.

| Result | Command |
| --- | --- |
| Tight against roomy boxes, validation rats | `choose_snapshot.py` for `first`, `room`, and `room384 --finder-run room` |
| SuperAnimal against ImageNet | `choose_snapshot.py imagenet --finder-run first`, then `records/scripts/first_run/compare_starts.py` |
| Usual against varied images, new rigs | `choose_snapshot.py` for `practice` and `practice_vary --finder-run practice`, then `records/scripts/first_run/compare_practice.py` |
| Tight against roomy crops, new rigs | `choose_snapshot.py` for `practice_vary_room` and `practice_vary_room384`, both with `--finder-run practice_room`, then `records/scripts/hard_500/compare_crops.py` |
| Middle of the tail | `records/scripts/hard_500/tail_middle.py`, and `tail_curves.py` by how much it bends |
| Our own frames | `records/scripts/hard_500/score_added.py`, `score_added_again.py` |
| Adapting to one rat | `records/scripts/adapting/*.sh`, then `compare_settings.py` |
| Test rats and rigs, once, for the chosen model | `add_scene.py --splits test_new_animal test_new_rig`, then `score_test.py RUN --pose 30 --finder-run room --finder 10`, both with the run's `--data` |
| A new rat with 0, 10 and 50 labelled frames | `records/scripts/release/new_rats.sh GPU BASE RAT...`, then `new_rats_table.py` |
| A new rig with 0, 10 and 50 labelled frames | `records/scripts/release/new_rig.sh GPU BASE RIG RAT...`; in a known rig, `known_rig.sh` |
| The rat finder teaching itself a rig, without labels | `records/scripts/release/self_taught.py RAT 50 0 one [rig=maze]`, after `check_videos.sh` for the rat's first two recordings. For the command itself: `rat-pose track` and `rat-pose adapt --tracked` from a folder of the scored model (`scripts/save_model.py`), then `self_taught_check.py MODEL RAT` |
| Whole recordings of a test rig | `records/scripts/release/rig_videos.py`, `rig_videos.sh`, then `rig_videos_score.py` |
| Thirteen rats no version had seen, for `shared-2` | `records/scripts/release/pick_final.py`, `pick_final_frames.py`; `rig_bodies/make_batch.py`, `make_assignments.py`, `collect_pairs.py`; `check_videos.sh`; then `rig_bodies/score_held.py final RUN-with-FINDER...` |
| Teaching the one that failed ten labelled frames | `records/scripts/release/labels_project.py`, `adapt_l12.sh`, `adapted_score.py` |
| Our tracking beside another model's | `records/scripts/release/compare_video.py` |
| The released weights on whole recordings | `records/scripts/release/check_videos.sh`, then `score_tracks.py`, `compare_finders.py` and `first_run/check_tracks.py` |
| One change against the base, two seeds each | `records/scripts/guide/compare.py ROOT BASE,BASE_seed1 RUN,RUN_seed1` |

## Whole videos

```bash
uv run scripts/track_video.py RUN VIDEO.mp4 OUT.parquet --pose 30 --finder 10 --finder-run room
```

The scripts in `records/scripts/first_run/` check such tracks against limits from hand labels
(`check_tracks.py`), the lab's own models (`read_lab_tracks.py`, `compare_lab.py`, `compare_lab_fair.py`),
the headstage gyroscope (`read_sensors.py`, `compare_sensor.py`) and reward ports (`compare_ports.py`).
`records/scripts/finder/` saves the finder's five best boxes (`save_boxes.py`), compares the best box with the
path through the video (`compare_paths.py`) and draws where they differ (`view_paths.py`).
They are kept as they were run: expect to change folders at the top, and the name
`redLED` to `redLED_C`.

## Frames we labelled

| Step | Command |
| --- | --- |
| Choose recordings and track five minutes of each | `records/scripts/hard_500/pick_videos.py`, then `mine_videos.sh GPU` |
| Find hard moments | `read_lab_drafts.py`, `align_tracks.py`, `pick_moments.py`, `pick_lights.py`, `pick_wires.py` |
| Cut pictures and draft the points | `make_batch.py NAME SEED` |
| Claude looks at every picture and changes the drafts | `fix_drafts.py NAME` with `fixes/NAME.json` |
| Put the tail middle halfway along the tail | `place_tail_middle.py` |
| Compare with the empty scene: a tail or hip that is there without the rat is a tube, cable or rail | `compare_empty.py` |
| Split off the frames a person has to see | `split_batch.py NAME NUMBER ...` |
| A person checks them | [checking-labels.md](checking-labels.md) |
| Save | `save_checked.py NAME CHECKED_BY` |

`make_batch.py` chose the frames at random from `moments.csv` and `lights.csv`, which are not kept, so
the exact frames are in `key.json` of each batch in `records/hard-500/`, with the drafts and the labels
that came back.

The trial of Claude as a labeller and the hard test frames are described in
[drafting-trial.md](drafting-trial.md) and [records/README.md](../records/README.md).

## Finding wrong labels

`records/scripts/label_check/judge_all.sh` lets six models place every labelled point, `rank_labels.py` sorts the
points by how far the models put them from the label, `led_light.py` looks for light at blank LEDs and
`draw_labels.py` draws the suspects. `decisions.py` holds what was decided and adds it to `label_corrections.csv`.
