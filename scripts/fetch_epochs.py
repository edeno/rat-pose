"""Save each recording epoch's environment from the lab database.

The DeepLabCut projects do not say which rig a video came from; Spyglass does. This
runs one SELECT with your usual DataJoint login and changes nothing. Rerun it when
there are new recordings:

    uv run --with "datajoint<0.15" scripts/fetch_epochs.py
"""

import argparse
from pathlib import Path

import datajoint as dj
import pandas as pd

QUERY = """
    SELECT t.nwb_file_name, t.epoch, t.task_environment
    FROM common_task._task_epoch t
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/epochs.parquet"))
    out = parser.parse_args().out
    epochs = pd.DataFrame(dj.conn().query(QUERY, as_dict=True).fetchall())
    out.parent.mkdir(parents=True, exist_ok=True)
    epochs.to_parquet(out)
    print(f"{len(epochs)} epochs saved to {out}")
