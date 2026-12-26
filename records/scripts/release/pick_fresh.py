"""Draw rats and runs for the last fresh test, and take one picture of each to judge.

usage: pick_fresh.py GROUP N   (from the repository)

Prints the first N of the group's rats in the order of the draw, each with one maze run,
and saves the picture from the middle of the run's first 30 minutes in
runs/rig_bodies/fresh/look. The original is only read; the first 30 minutes are copied
without re-encoding into runs/tracks/fresh, read-only.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCE, SEED, SECONDS = Path("/path/to/video"), 1226, 1800
OUT, LOOK = Path("runs/tracks/fresh"), Path("runs/rig_bodies/fresh/look")
GROUPS = {
    "fan": "archibald bernard despereaux gus herman hugo montague roquefort",
    "spoke": "eliot haydn molly ninja",
    "haight": "sc1003 sc95",
    "l": "l10 l15 l16 l5 lf1",
}
RUN = re.compile(r"\d{8}_([A-Za-z0-9]+)_\d+_(r\d+|\w*Session\w*)(\.1)?\.(h264|mp4)$")


def length(path: Path) -> int:
    """Number of frames, by counting the packets of the video."""
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets"]
    command += ["-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)]
    done = subprocess.run(command, check=True, capture_output=True, text=True)
    return int(done.stdout.strip().strip(","))


group, n = sys.argv[1], int(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
LOOK.mkdir(parents=True, exist_ok=True)
runs: dict[str, list[Path]] = {}
for path in sorted(SOURCE.iterdir()):
    match = RUN.match(path.name)
    if match and 20e6 < path.stat().st_size < 10e9:
        runs.setdefault(match[1].lower(), []).append(path)
rng = np.random.default_rng([SEED, list(GROUPS).index(group)])
order = [
    (rat, rng.permutation(len(runs[rat])))
    for rat in rng.permutation([r for r in GROUPS[group].split() if r in runs])
]
for rat, picks in order[:n]:
    for pick in picks:  # the first run of at least five minutes
        path = runs[rat][pick]
        copy = OUT / f"{path.name.split('.')[0]}.mp4"
        if not copy.exists():
            rate = ["-framerate", "30"] if path.suffix == ".h264" else []
            command = ["nice", "ffmpeg", "-v", "error", *rate, "-i", str(path)]
            command += ["-t", str(SECONDS), "-an", "-c", "copy", str(copy)]
            subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
            copy.chmod(0o444)
        frames = length(copy)
        if frames >= 5 * 60 * 30:
            break
        print(f"{path.name}: {frames} frames, too short", flush=True)
    picture = LOOK / f"{copy.stem}.png"
    chosen = f"select=eq(n\\,{frames // 2})"
    command = ["ffmpeg", "-v", "error", "-y", "-i", str(copy), "-vf", chosen]
    subprocess.run([*command, "-frames:v", "1", str(picture)], check=True)
    print(
        group, rat, path.name, f"{path.stat().st_size / 1e6:.0f} MB", frames, flush=True
    )
