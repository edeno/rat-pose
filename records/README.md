# Records

What was done and decided, so that it can be repeated or questioned later. Read
[docs/notes.md](../docs/notes.md) first; this folder is the detail behind it.

- `log.md`: decision log.
- `dataset.md`: checksums and counts of the dataset in use. `dataset-images.csv`: the same image by
  image, for `scripts/check_dataset.py`.
- `runs/`: the settings of every shared training run.
- `hard-500/`: the training frames labelled so far, batch by batch: what each source drafted
  (`models.json`, `modelkey.json`), the drafts a person was given (`draft.json`, `key.json`) and what came
  back (`checked.json`). In a batch ending in `-sure`, Claude did the checking.
- `labelling-trial/`, `hard-01/`, `hard-02/`: for each labelling round, the instructions and guide
  as given (`TASK.md`, `guide-as-used.md`), which frames and crops (`key.json`), and the labels that
  came back. Coordinates are crop pixels; `key.json` maps them to the original image.
- `scripts/`: one-off analysis, exactly as run and not maintained. Paths to temporary folders in
  them no longer exist. Anything needed twice belongs in `scripts/` or `src/`, with a test.

Two scripts read these files from `runs/checking/`, under other names. To rebuild the hard test set:

```bash
mkdir -p runs/checking
for f in key checked draft tags; do cp records/hard-01/$f.json runs/checking/hard-01-$f.json; done
for b in a b c; do cp records/hard-02/batch-$b.json runs/checking/hard-02-$b.json; done
for f in key decisions; do cp records/hard-02/$f.json runs/checking/hard-02-$f.json; done
uv run python records/scripts/compare_hard_02.py
uv run python records/scripts/write_hard_set.py
```

They use the older name `redLED`, so run them on a dataset that still has it, or change the name.

Not kept: the guide used for the pilot, which was revised after it; how the 19 frames of `hard-01` were
picked from its two candidate lists; and `examples.png`, which `choose_trial.py` draws again.

Frames are named by the MD5 of the image file, so they can be found again after a rebuild.
