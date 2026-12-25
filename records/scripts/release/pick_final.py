"""Draw the recordings of rats nobody has looked at, for the final test.

usage: pick_final.py   (from the repository)

Draws rats at random within each kind of rig, and for each one recording at random
among its runs on the maze (camera 1, under 10 GB), by file name and size only. Copies
the first 30 minutes without re-encoding into runs/tracks/final, read-only; the original
is only read. Writes runs/tracks/final-recordings.txt (lines "VIDEO RECORDING").
"""

import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE, OUT, SEED, SECONDS = (
    Path("/path/to/video"),
    Path("runs/tracks/final"),
    24,
    1800,
)
# kind of rig: how many rats, and which are unread
RIGS = {
    "fan maze": (
        3,
        "archibald bernard despereaux fievel gus herman hugo montague pippin"
        " remy roquefort",
    ),
    "spoke maze": (2, "eliot haydn julio klein molly ninja"),
    "haight rooms": (2, "sc1003 sc18 sc94 sc95"),
    "other fork maze": (2, "l5 l10 l12 l15 l16 l19 lf1"),
    "laurent's track": (1, "laurent"),
    "others with lights": (3, "fern isaac shylu"),  # added when three wore none
}
NAME = re.compile(r"\d{8}_([A-Za-z0-9]+)_\d+_(r\d+|\w*Session\w*)(\.1)?\.(h264|mp4)$")

seen = set(pd.read_parquet("data-next/images.parquet").animal.str.lower())
files: dict[str, list[Path]] = {}
for path in sorted(SOURCE.iterdir()):
    match = NAME.match(path.name)
    if match and path.stat().st_size < 10e9:
        files.setdefault(match[1].lower(), []).append(path)
rng = np.random.default_rng(SEED)
OUT.mkdir(parents=True, exist_ok=True)
lines = []
for rig, (n, rats) in RIGS.items():
    rats = rats.split()
    if both := seen & set(rats):
        raise ValueError(f"already in the dataset: {both}")
    for rat in sorted(rng.choice(rats, n, replace=False)):
        path = files[rat][rng.integers(len(files[rat]))]
        name = path.name.split(".")[0]
        copy = OUT / f"{name}.mp4"
        if not copy.exists():
            rate = ["-framerate", "30"] if path.suffix == ".h264" else []
            command = ["nice", "ffmpeg", "-v", "error", *rate, "-i", str(path)]
            command += ["-t", str(SECONDS), "-an", "-c", "copy", str(copy)]
            subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
            copy.chmod(0o444)
        lines.append(f"{name} {copy}")
        print(rig, path.name, f"{path.stat().st_size / 1e6:.0f} MB", flush=True)
Path("runs/tracks/final-recordings.txt").write_text("\n".join(lines) + "\n")
