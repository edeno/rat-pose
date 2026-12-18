# Tracking your rat

You need a model folder ([model card](model-card.md)) and a computer with a GPU. Run the commands from this repo after `uv sync`.
Nothing you run here changes the shared model or your recordings.

## 1. Track a video

```bash
uv run rat-pose track MODEL VIDEO... --out RESULTS
```

Expect it to take somewhat longer than the video lasts: about 18 frames a second on our busy server. `VIDEO` may be an `.mp4`, or the
`.h264` from the recording together with its frame rate, such as `--fps 30`: the file itself does not say it.
Use the original recording: a video cut without encoding it again is refused, because its frame numbers
no longer match the recording's times. For each video, `RESULTS` gets:

| File ends in | Contents |
| --- | --- |
| `.h5` | every point in every frame with its confidence, laid out as DeepLabCut does |
| `_filtered.h5` | the same, without unsure points and brief jumps, and with gaps up to 0.5 s filled by a straight line |
| `_doubts.csv` | stretches of frames where a point is missing, filled or jumps, or the LEDs are too far apart |
| `_summary.json` | the model's version, how often each point was found, and in how many frames the light was too rare to compare with the empty scene |
| `_clip.mp4` | three pieces of 10 s: the two most doubtful, and an ordinary one |

Use `_filtered.h5` for analysis. Missing points are blank there, with confidence 0. No point is smoothed.

**Watch the clip first.** A point can be confident and wrong, and only a person can see that. Rely on the
LEDs, the tail base and the hips. Check the others on your own video before using them, the tail tip above all.

## 2. If it is not good enough, label a few frames

```bash
uv run rat-pose pick-frames PROJECT RESULTS/*_summary.json --frames 20
```

This makes a DeepLabCut project with frames from your videos, half of them from doubtful moments. The points
are already drafted. Open `PROJECT/config.yaml` in DeepLabCut, go to *Label frames*, and correct **every** frame:

- Move points that are off, and delete points you cannot see.
- Delete an LED only if it really is out of sight: a missing LED teaches the model "not there". If you are
  unsure about another point, delete it.
- [labelling-guide.md](labelling-guide.md) says where each point goes.
- Save each video's labels. Videos you did not save are refused in the next step.

Fifty frames are better than 20: with 20 or fewer, some choices of frames made a rat slightly worse.
Take frames from at least two videos, and from each rig you want to track. Keep one video out to judge the result.

**A rig the model has not seen needs this step.** There the rat finder can settle on a pump or a cable
and stay on it, so that most points are missing or sit on equipment in the clip. In the one rig we
tested this way the rat was found in 16 to 83% of frames, depending on the rat. The drafted points are then
of little use: place them yourself. Label the body as well as the LEDs, because frames with labels on the
head alone cannot teach the rat finder.

## 3. Adapt the model to your rat

```bash
uv run rat-pose adapt MODEL PROJECT --animal NAME --out MODELS/shared-1-NAME
```

This takes a few minutes on a GPU and makes a new model folder. The recordings must still be where they
were when you picked the frames: the model compares each frame with the rest of its video. If they moved,
change their paths under `video_sets` in `PROJECT/config.yaml`. Track the video you kept out with both models and compare the two clips.
The new version is for that rat: do not assume that it is better for others.

Both parts of the model learn your frames: the rat finder, and the pose model that places the points.
In the new rig we tested, 10 frames of one rat brought the rat finder from 16 to 83% of frames to 89 to
99.5%, and 50 frames to 94.5 to 100%; the LEDs were then usable in 91% of frames or more. In rigs the
model knows, teaching the rat finder changed nothing. `--keep-finder` leaves it as it was.

## Keep the version with your tracks

The name of every result has the version of the model in it, such as `shared-1-4c6910d6`. The last part
changes whenever the weights of either part do. `model.json` in the model folder says what a version was made from.

## Help the shared model

Give your corrected project to whoever looks after the shared model. Labels can be combined, but two
adapted models cannot. They are used for training only after someone has checked them, and never if the rat is one
of those kept apart for testing.

## Licence

The weights started from SuperAnimal, whose licence does not allow commercial use.

## How the rat is followed

- The rat finder looks at every frame on its own and can prefer something that looks like a rat. Tracking
  keeps its five best boxes per frame and follows the path through the video that fits one moving animal.
  That corrects brief mistakes. It does not help where the finder prefers a piece of equipment in most
  frames, as in a rig it has not seen: teach it that rig with labelled frames (step 3).
- `tailMid` in cleaned tracks is worked out, not read off: it is halfway along an arc through the tail's
  base, its tip and the model's own middle point. It is the model's point where an end is unsure or the tail
  curls past a half circle, the midpoint of base and tip where only the middle is unsure, and missing where the
  three points contradict each other.
- Ignore `whiteLED`, `spine3` to `spine5` and the paws. The model had almost no labels for them.

Saved tracks use the body part names of Spyglass's Position V2. Two exceptions: `hindJointL` and
`hindJointR` (the hips) have no name there, and the points `hoodBase` and `back` are not saved.
