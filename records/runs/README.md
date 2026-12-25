# Settings of every shared training run

`RUN-PART.json` is the `run.json` that `scripts/train_shared.py` wrote: every setting, the seed, the
commit, checksums of the dataset's tables, the rats and the number of training entries. `None` or a
missing setting means the option did not exist yet, and the run used what is now the default.

Paths in them are from the server they ran on. The commits are from the private history before this
repository was published. For the runs until 2026-12-17, the table says whether the
code that decides the training (`train.py`, `coco.py`, `train_shared.py`) has changed since.

| Run | Parts | Commit | Training code since then |
| --- | --- | --- | --- |
| `overfit20` | pose | `082b6cd` | changed |
| `overfit20-final`, `smoke-final` | pose; finder | `38e6877` | changed: later options added |
| `first` | pose, finder | `38e6877` | changed: later options added |
| `room`, `room384` | pose, finder; pose | `d4af646` | changed: later options added |
| `imagenet` | pose | `95a8632` | changed: later options added |
| `practice`, `practice_vary` | pose, finder; pose | `8ec554d` | the same |
| `practice_imagenet` | pose | `1e44969` | the same |
| `practice_room`, `practice_vary_room`, `practice_vary_room384` | finder; pose; pose | `a492fc9` | the same |
| `scene296`, `scene296_seed1`, `all296_seed1` | pose | `5e79e2a` | changed: a wrong LED label that was removed no longer counts as hidden |
