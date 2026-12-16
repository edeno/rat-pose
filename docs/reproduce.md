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

Our build is listed in [records/dataset.md](../records/dataset.md) and image by image in
`records/dataset-images.csv`. Two things to know when comparing with our runs:

- 61 labels with wrong names were corrected on 2026-12-16 (`label_corrections.csv`). Every run in the table
  below was trained before that, on 40 uncorrected labels in 8 of about 18,000 training frames.
- `added_labels.csv` holds frames labelled after those runs. Empty it to train on the same frames as we did.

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

Runs named `practice` leave four rigs out of training, to compare settings on rigs the model never saw.
`practice_vary_room` is the one the next model builds on.

## Scores

`uv run scripts/choose_snapshot.py RUN --finder-run FINDER_RUN` predicts the validation frames with every
saved version and scores them. It takes about 5 minutes a version.

| Result | Command |
| --- | --- |
| Tight against roomy boxes, validation rats | `choose_snapshot.py` for `first`, `room`, and `room384 --finder-run room` |
| SuperAnimal against ImageNet | `choose_snapshot.py imagenet --finder-run first`, then `records/scripts/first_run/compare_starts.py` |
| Usual against varied images, new rigs | `choose_snapshot.py` for `practice` and `practice_vary --finder-run practice`, then `records/scripts/first_run/compare_practice.py` |
| Tight against roomy crops, new rigs | `choose_snapshot.py` for `practice_vary_room` and `practice_vary_room384`, both with `--finder-run practice_room`, then `records/scripts/hard_500/compare_crops.py` |
| Middle of the tail | `records/scripts/hard_500/tail_middle.py` |

## Whole videos

```bash
uv run scripts/track_video.py RUN VIDEO.mp4 OUT.parquet --pose 30 --finder 8 --finder-run practice_room
```

The scripts in `records/scripts/first_run/` check such tracks against limits from hand labels
(`check_tracks.py`), the lab's own models (`read_lab_tracks.py`, `compare_lab.py`, `compare_lab_fair.py`),
the headstage gyroscope (`read_sensors.py`, `compare_sensor.py`) and reward ports (`compare_ports.py`).
They are kept as they were run: expect to change folders at the top.

## Frames we labelled

| Step | Command |
| --- | --- |
| Choose recordings and track five minutes of each | `records/scripts/hard_500/pick_videos.py`, then `mine_videos.sh GPU` |
| Find hard moments | `read_lab_drafts.py`, `align_tracks.py`, `pick_moments.py`, `pick_lights.py` |
| Cut pictures and draft the points | `make_batch.py NAME SEED` |
| Claude looks at every picture and changes the drafts | `fix_drafts.py NAME` with `fixes/NAME.json` |
| Put the tail middle halfway along the tail | `trace_tails.py` |
| Split off the frames a person has to see | `split_batch.py NAME NUMBER ...` |
| A person checks them | [checking-labels.md](checking-labels.md) |
| Save | `save_checked.py NAME CHECKED_BY` |

`make_batch.py` chose the frames at random from `moments.csv` and `lights.csv`, which are not kept, so
the exact frames are in `key.json` of each batch in `records/hard-500/`, with the drafts and the labels
that came back.

The trial of Claude as a labeller and the hard test frames are described in
[drafting-trial.md](drafting-trial.md) and [records/README.md](../records/README.md).
