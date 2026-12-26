# The model as a DeepLabCut project, and in Spyglass

`next_whole_vary` finds the points in the whole picture and needs nothing but DeepLabCut 3 (made and tested
with 3.0.3). This writes it as an ordinary project:

    uv run scripts/save_dlc_project.py next_whole_vary FOLDER

Give the folder where the project will stay: its `config.yaml` holds the full path, and so does
`pytorch_config.yaml`. After moving it, change `project_path` in both. The project has weights and settings
but no labelled pictures.

- **14 points:** `greenLED`, `redLED_C`, `redLED_L`, `redLED_R`, `nose`, `earL`, `earR`, `spine1`, `spine2`,
  `hindJointL`, `hindJointR` (the hips, at the haunch), `tailBase`, `tailMid`, `tailTip`; see
  [standard-points.md](standard-points.md). The trained model has 11 more outputs that had labels in at most 37
  of 27,576 pictures. They are cut off. The 14 come out as before the cut, to 0.00002 pixels.
- The side red lights were not in the test on new rats.
- **Padding is fixed** at the top left. DeepLabCut's default place is random, and the points then move.
- Read points at a **confidence of 0.5** or more.

## How good it is on a rat it has never seen

Six rats that no version had seen, 145 frames, scored once on 2026-12-26 with marks set beforehand (fan maze,
spoke maze and haight rooms: kinds of rig it has had some of, so this says nothing about a new kind of rig).
Right is within a tenth of a body length at a confidence of 0.5 or more.

| | Right | Sure and wrong |
|---|---|---|
| Lights | 278 of 285 (98%; the lowest rat 93%) | 6 (2.1%, just over the 2% allowed) |
| Tail base | 55 of 60 (92%) | 4 |
| Hips | 89 of 99 (90%) | 6 |
| Tail tip | 51 of 53 | 1 |

Head position is 0.8% of a body length off at the median and 4% at the 95th percentile; head direction 2.5 and
12 degrees.

- **Clear walls that mirror a ring of lights fool it.** In one spoke-maze recording a light jumps to the mirrored
  ring about once in 45 frames. With two small lights in the haight rooms: 100 of 100 right and no jumps.
- **Do not read the ears where you cannot see them.** In dark recordings it puts them beside the red light, and is
  sure of it. It does the same, less often, with a hidden tail base, hips and spine.

## Position V2

Tested on 2026-12-26 with the code of Spyglass pull request 1648 at `13c47af10`, in a database of its own: import,
inference on two `.h264` clips of a lab recording (547 frames, of a rat that is in training), position,
direction and velocity, and the merge table. The points were those of our own tracks (median 0.02 to 0.15
pixels apart, at most 3).

```python
from spyglass.position.v2.estim import (
    PoseEstim,
    PoseEstimSelection,
    PoseParams,
    PoseSelection,
    PoseV2,
)
from spyglass.position.v2.train import BodyPart, Model

# Once, by an admin: the only two names that are not on the list
for name in ("hindJointL", "hindJointR"):
    BodyPart().insert1({"bodypart": name})

model = Model().load("FOLDER/config.yaml", external_videos=True)

# Once: the default settings with a lower threshold
PoseParams.insert_default(skip_duplicates=True)
usual = (PoseParams & {"pose_params_id": "default"}).fetch1()
smoothing = {**usual["smoothing"], "likelihood_thresh": 0.5}
PoseParams().insert_custom("ratpose", usual["orient"], usual["centroid"], smoothing)

keys = PoseEstimSelection().insert_from_videofile(
    model["model_id"], restriction={"nwb_file_name": "..."}
)
PoseEstim().populate(keys, make_kwargs={"device": "cuda:0"})
for key in keys:
    selection = {**key, "pose_params_id": "ratpose"}
    PoseSelection().insert1(selection)
    PoseV2().populate(selection)
```

- **Without the two hip names the import stops** ("not in BodyPart"). All others are accepted.
- **Do not use the default threshold of 0.95 with this model.** Its confidence is lower than that for many lights
  that are right: of 413 on new rats 408 are right at 0.5 or more and 144 at 0.95 or more, with one wrong at 0.5 and
  none at 0.95. In whole recordings both lights pass in 80 to 99% of frames at 0.5 and in 31 to 88% at 0.95. When one
  light is dropped, the position moves to the other: in the two clips the default was 10 pixels off at the median
  (1.5 and 2.0 at 0.5), and the direction was missing in 10% and 89% of frames (none at 0.5).
- The defaults take the **green light as the front one**. For a rig with red in front, swap `bodypart1` and
  `bodypart2` in `orient`.
- The default smoothing is a trailing average, applied to each point and again to the position. Two frames
  long, it puts the position one frame (33 ms) late. This is so for any model.
- `Model().verify` calls the model invalid because `net_type` is missing. DeepLabCut 3 does not allow that entry in
  `config.yaml`, so this is no fault of the project, and nothing else depends on it.
- Not tested: training the model further from within Spyglass.
