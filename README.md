# rat-pose

One DeepLabCut model for the lab's implanted rats, built from labels people have already made.

- **The model to use is `next_whole_vary`**, saved as an ordinary DeepLabCut project that runs in DeepLabCut
  and Spyglass without this package: [docs/deeplabcut-project.md](docs/deeplabcut-project.md). In six rats
  that were kept aside until the end it placed 278 of 285 head lights right without any labelling.
- `shared-2` is an experiment that needs this package to run: a rat finder, a pose model and a picture of the
  empty scene. Its [model card](docs/model-card.md) and [one-page guide](docs/quick-guide.md) describe it. Where it
  failed, 10 to 50 labelled frames of the rat or rig have repaired it so far.

[docs/notes.md](docs/notes.md) says how the models were made and what we learned, and
[docs/baselines.md](docs/baselines.md) has the scores they had to beat. The weights are not in this repo.

## Setup

```bash
uv sync
uv run pytest                 # -m "not slow" skips the slowest ones
uv run ruff check . && uv run mypy
cp lab.example.yaml lab.yaml  # then fill in where your lab keeps its files; git ignores it
```

That installs DeepLabCut, which the model and every command below use. Work on a SLEAP model
([docs/sleap-practices.md](docs/sleap-practices.md)) has its own environment, because the two tools cannot
be installed together:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-sleap
uv sync --no-group dlc --group sleap
uv run --no-group dlc --group sleap pytest   # the DeepLabCut tests are skipped here
```

## Track your own videos

[docs/deeplabcut-project.md](docs/deeplabcut-project.md) is about the model as a plain DeepLabCut project, and
its use in Spyglass. [docs/using-the-model.md](docs/using-the-model.md) explains how to track a video, and how to adapt the
model to a new rat with a few labelled frames.

## Build the dataset

```bash
uv run --with "datajoint<0.15" scripts/fetch_epochs.py   # once, or after new recordings
uv run rat-pose build-dataset
```

The first command looks up which rig each video came from, with your usual lab database login.
It only reads. The second needs about 11 GB and prints what it built. Results are in `data/`:

| File | Contents |
| --- | --- |
| `images/` | one copy of each labelled frame |
| `images.parquet` | animal, video, rig, camera view and split of each frame |
| `points.parquet` | one row per labelled point, in pixels |
| `sources.parquet` | every original label, before merging |
| `conflicts.csv` | points left out because labels of one frame differ by over 10 px |
| `report.csv` | files and points that could not be used, and why |
| `annotations/` | `train.json` and `val.json` for DeepLabCut. `train_shared.py` makes its own, with hidden LEDs |

## When someone adds new videos

New videos are left out until their camera view is recorded, because side and below views
would confuse the model:

1. Run `uv run rat-pose build-dataset`, then `uv run rat-pose video-sheets`.
2. Look at the sheets in `data/sheets/`.
3. If `data/sheets/index.csv` gives no environment for a video, check that it is not one of the
   held-out rigs in `splits.yaml`. The database did not say, so nothing else will catch it.
4. Add each video under `top`, `side` or `below` in `src/rat_pose/views.yaml`, and rebuild.

A keypoint name the repo has not seen stops the build. Add it to `keypoints.yaml`, either as an
alias or under `dropped`. An unknown environment does too. Check that it is not another spelling of a
held-out rig, then add it to `other_rigs` in `splits.yaml`. If it is another spelling,
add it to `_SPELLINGS` in `metadata.py` instead.

## Frames we label ourselves

Their labels go in `src/rat_pose/added_labels.csv` and the images in `data/added/`, named by
the MD5 of the file. The build adds them to the lab's labels and stops if one is not a training
frame. Keep a copy of the images: they cannot be made again bit for bit.

## Repeat our results

[docs/reproduce.md](docs/reproduce.md) has the command for each result.

## Rules

- The lab's DeepLabCut projects are read, never changed. Corrections to their labels, such as
  `swapped_leds.yaml` and `label_corrections.csv`, are applied to our copy when the dataset is built.
- Images, the lab's labels and model weights stay out of git. Our own labels of test frames are in it.
- Write down decisions in `records/log.md`, and what we learn in [docs/notes.md](docs/notes.md).
- `splits.yaml` holds out whole animals and rigs. Some rats in a held-out rig
  also train, on their videos from other rigs. Do not train on them or tune against the
  test splits: they are how we know the model works on a new rat.

## Licence

The code and our own labels are under the [MIT licence](LICENSE). The lab's recordings, images and labels
and the trained weights are not included. Models started from SuperAnimal weights also fall under the
licence of those weights, which does not allow commercial use.
