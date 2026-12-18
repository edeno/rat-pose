# Checking drafted labels

Drafts are checked in [Keypoint Draft](https://github.com/gen21kawa/keypoint-draft), which runs in
a browser and keeps corrections separate from the drafts. Where each point goes is in the
[labelling guide](labelling-guide.md).

## Make the pictures

FOLDER needs one PNG per frame, named as in the draft. For a round that has a `key.json`:

```python
import json
from pathlib import Path
from PIL import Image
from rat_pose.drafting import Crop

for name, k in json.loads(Path("records/hard-01/key.json").read_text()).items():
    crop = Crop(k["x"], k["y"], k["side"], k["size"])
    crop.render(Image.open(f"data/images/{k['image_id']}.png")).save(
        f"FOLDER/{name}.png"
    )
```

`choose_crop` in the same module makes the crop for a new frame.

## Start it

```bash
KD="git+https://github.com/gen21kawa/keypoint-draft@2083539e01321f44e7a3a84f4f77e7b3e9e8ee1e"
uv run --no-project --python 3.12 --with "$KD" python scripts/check_labels.py load FOLDER DRAFT.json
uv run --no-project --python 3.12 --with "$KD" keypoint-draft --no-browser --port 8765
```

On your own computer, run `ssh -L 8765:localhost:8765 HOST`, then type
`localhost:8765` into a new browser tab and give it the full path of FOLDER. Do not click a link to
it: the editor refuses that with "Cross-site requests are disabled".

## Check a frame

- Drag a point to move it. To place a point that has none, select its name, then click the image.
- **Remove point** (Delete) means hidden: the point is in the scene but cannot be seen. If you can see the
  body part and are only unsure of the exact place, leave the point and say so in your notes.
- **Accept & next** (A) when every point is right. Only accepted frames are read back.
- Do not press **Run model** or **Run all**. They would send frames to an outside service and can
  replace your corrections. Without an API key they cannot run, so do not enter one.

Corrections save as you go, so you can stop at any time.

## Read the labels back

```bash
uv run --no-project --python 3.12 --with "$KD" python scripts/check_labels.py read FOLDER CHECKED.json
```
