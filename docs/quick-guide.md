# Tracking a rat with the shared model: one page

For implanted rats filmed from above. More in [using-the-model.md](using-the-model.md); how good it is and where it
fails in the [model card](model-card.md).

**Once**, on a computer with a GPU, make your own copy of the code. In the lab:

```bash
git clone /path/to/rat-pose && cd rat-pose && uv sync
cp /path/to/rat-pose/lab.yaml .      # who labelled which older project
```

If git complains about "dubious ownership", run the `git config` line that it prints, then try again. `MODELS` below
is `/path/to/rat-pose/runs/models`. Outside the lab, ask whoever looks after this repository.

**1. Track.** Your recording is only read.

```bash
uv run rat-pose track MODELS/shared-2 VIDEO --out RESULTS      # .h264 files also need --fps 30
```

It prints the number of frames. Check that it is the number of times saved with the recording, above all if it says
that the recording is damaged: otherwise the positions belong to other moments.

**2. Watch `RESULTS/..._clip.mp4`**, 30 seconds with the two most doubtful moments of the recording. Do the points sit
on the rat? Then use `..._filtered.h5`, a DeepLabCut file. Points the model was not sure of are blank in it.

**3. Only if they do not**, choose frames, correct them in DeepLabCut, and teach the model:

```bash
uv run rat-pose pick-frames PROJECT RESULTS/*_summary.json --frames 20
uv run rat-pose adapt MODELS/shared-2 PROJECT --animal NAME --out MODELS/shared-2-NAME
```

Leave out of `RESULTS/*` the video you want to judge the result by. Track that one with the new model too, into
another folder, and compare the two clips. The hips of older lab projects lie on the flank and are not taught. In a
new rig, let the rat finder teach itself first: it needs no labels (`adapt --tracked`, step 2 of the long guide).

**What to expect in a rat it has never seen**

| | Without labels |
| --- | --- |
| Lights | 98% right in the nine rats tested; hidden ones are left out, not guessed |
| Hips, tail base, spine, tail | about 90% right where the body can be seen and the camera looks straight down; little in a dark maze |
| Nose, ears | not tested enough: check them on your video |
| Slanted camera, infrared light, one white light | label some frames, or do not use the lights |

**The points.** Label them like this, and every project means the same thing. Left and right are the rat's own.

| Name | Where |
| --- | --- |
| `greenLED`, `redLED_C` | the middle of the light; of a half ring, the middle of its arc |
| `nose` | the tip of the snout |
| `earL`, `earR` | the middle of each ear |
| `spine1` | on the midline between the shoulders |
| `spine2` | on the midline at the rear of the shoulder blades, a short step behind `spine1` |
| `hindJointL`, `hindJointR` | the hip: the outer edge of the body where the haunch is widest |
| `tailBase` | where the tail leaves the body |
| `tailMid`, `tailTip` | halfway along the tail, and its end |

- **Cannot see it? Leave it out**, also under a bar or cable. Never guess from the other points.
- A light's reflection in a wall is not the light. If you cannot tell which is which, delete every point of that frame.
- For the head's position use the middle of the two lights. Which light is in front differs between headstages.
