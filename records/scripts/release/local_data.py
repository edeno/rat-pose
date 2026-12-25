"""The tables of a dataset, for pictures copied to another disk.

usage: local_data.py DATA OUT PICTURES      (from the repository, PYTHONPATH=src)

Writes DATA's tables into OUT, unchanged but for the pictures' paths, which become
PICTURES/<file name>; the file names are the picture's ids and so stay unique. For
training on a server that reads the pictures' own disk too slowly. Copying them there is
left to tar or rsync.
"""

import shutil
import sys
from pathlib import Path

from rat_pose.build import read_dataset

data, out, pictures = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
images, _, _ = read_dataset(data)
images["path"] = pictures + "/" + images.path.map(lambda path: Path(path).name)
if images.path.duplicated().any():
    raise ValueError("two pictures have the same file name")
out.mkdir(parents=True, exist_ok=True)
images.to_parquet(out / "images.parquet", index=False)
for table in ("points.parquet", "conflicts.csv"):
    shutil.copy2(data / table, out / table)
print(f"{len(images)} pictures in {pictures}")
