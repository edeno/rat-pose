# ruff: noqa: E501
"""Write what each labelling agent is to do, in each labeller's folder of some batches.

usage: make_assignments.py PER_AGENT BATCH...   (from the repository)

Splits every labeller's frames into runs of at most PER_AGENT and writes, for each,
runs/rig_bodies/BATCH/<letter>/assignment-NN.md. The agent is told only to follow that file.
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path("runs/rig_bodies").resolve()
PYTHON = Path(".venv/bin/python").absolute()
TEXT = """You are labelling body points on pictures of rats. Work ONLY inside the folder
{folder} . Do not open, list or read anything outside that folder, and do not look at other
files in its out/ subfolder than the ones you make yourself, or at other assignment files.

1. Read TASK.md in that folder and follow it exactly. It tells you to read
   labelling-guide.md, examples.png and known.md (all in that folder). The task lists the
   points to label.
2. Your frames are {frames} (crops/NNN.png and near/NNN.png). Label all of them, and only
   those.
3. The only program you may run is the provided tool, from inside that folder:
   cd {folder} && {python} enlarge.py NNN X0 Y0 X1 Y1 NAME [BRIGHTER] [POINT:X:Y ...]
   Start every NAME with the prefix {prefix}_ (for example {prefix}_{first}_tail). Write no
   scripts of your own. Use at most about four enlargements a frame, including the one check
   picture the task asks for.
4. Write your labels with the Write tool to {folder}/out/{prefix}_labels.json in exactly the
   JSON format TASK.md shows: every point of the task's list for each of your frames, frame
   numbers as three-digit strings, plus notes.
5. Be honest: mark a point hidden when you would be guessing. Place each point by what you
   see of the body, as the guide describes it, never by measuring a distance from the LEDs.
   Left and right are the rat's own.

When done, reply with one line: the path of the file you wrote, how many points you placed
and how many you marked hidden, and the exact model name or id you are running as, as your
own instructions state it (say "unknown" if they do not). Nothing else.
"""

per_agent = int(sys.argv[1])
for batch in sys.argv[2:]:
    for folder in sorted(p.parent for p in (ROOT / batch).glob("?/crops")):
        numbers = sorted(p.stem for p in (folder / "crops").glob("[0-9][0-9][0-9].png"))
        parts = np.array_split(numbers, math.ceil(len(numbers) / per_agent))
        for n, part in enumerate(parts):
            text = TEXT.format(
                folder=folder,
                frames=", ".join(part),
                python=PYTHON,
                prefix=f"{folder.name}{n:02d}",
                first=part[0],
            )
            (folder / f"assignment-{n:02d}.md").write_text(text)
        print(batch, folder.name, len(numbers), "frames", len(parts), "assignments")
