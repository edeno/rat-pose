"""Split a drafted batch: frames for a person to check, and frames that Claude settled.

usage: split_batch.py NAME NUMBER [NUMBER ...]

The numbers go to ``NAME-ask/`` with its own draft and key, ready for check_labels.py. The
other frames become ``NAME-sure-checked.json`` and ``-key.json``, for save_checked.py.
"""

import json
import shutil
import sys
from pathlib import Path

name, ask = sys.argv[1], {f"{int(n):02}" for n in sys.argv[2:]}
folder = Path("runs/checking")
frames = json.loads((folder / f"{name}-draft.json").read_text())["frames"]
key = json.loads((folder / f"{name}-key.json").read_text())
unknown = ask - {frame[:2] for frame in frames}
if unknown:
    raise SystemExit(f"no such frames: {sorted(unknown)}")
(folder / f"{name}-ask").mkdir()
for part, labels in (("ask", "draft"), ("sure", "checked")):
    chosen = [f for f in frames if (f[:2] in ask) == (part == "ask")]
    out = {"frames": {f: frames[f] for f in chosen}}
    (folder / f"{name}-{part}-{labels}.json").write_text(json.dumps(out, indent=1))
    (folder / f"{name}-{part}-key.json").write_text(
        json.dumps({f: key[f] for f in chosen}, indent=1)
    )
    if part == "ask":
        for f in chosen:
            shutil.copy(folder / name / f"{f}.png", folder / f"{name}-ask")
    print(part, len(chosen))
