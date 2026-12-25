# Tracking your rat

In a hurry: [quick-guide.md](quick-guide.md) is one page.

You need a computer with a GPU, your own copy of this repository (see "Once" in the [quick guide](quick-guide.md)) and a
model folder. In the lab, the current model is `/path/to/rat-pose/runs/models/shared-2`
([model card](model-card.md)); elsewhere, ask whoever looks after this repository. Run the commands from your copy.
Nothing you run here changes the shared model or your recordings.

## 1. Track a video

```bash
uv run rat-pose track MODEL VIDEO... --out RESULTS
```

Expect it to take somewhat longer than the video lasts: about 22 frames a second on our server for large pictures (1196 x 1004). `VIDEO` may be an `.mp4`, or the
`.h264` from the recording together with its frame rate, such as `--fps 30`: the file itself does not say it. An `.mp4`
says it, but one made from a raw recording can be wrong (often 25). The command prints the rate and the length it
used; `--fps` puts it right.
Use the original recording: a video cut without encoding it again is refused, because its frame numbers
no longer match the recording's times. A raw `.h264` does not say how many frames it should have, so for one of those
**compare the number of frames printed with the number of times saved beside the recording**. Damage that can be seen
is reported. Two videos with the same file name need two `RESULTS` folders. For each video, `RESULTS` gets:

| File ends in | Contents |
| --- | --- |
| `.h5` | every point in every frame with its confidence, laid out as DeepLabCut does |
| `_filtered.h5` | the same, without unsure points and brief jumps, and with gaps up to 0.5 s filled by a straight line |
| `_doubts.csv` | stretches of frames where a point is missing, filled or jumps, or the LEDs are too far apart |
| `_summary.json` | the model's version, the frame rate, whether the recording is damaged, how often each point was found, and in how many frames the light was too rare to compare with the empty scene |
| `_clip.mp4` | three pieces of 10 s: the two most doubtful, and an ordinary one |

Use `_filtered.h5` for analysis. Missing points are blank there, with confidence 0. No point is smoothed.

**Watch the clip first.** A point can be confident and wrong, and only a person can see that. Rely on the
LEDs, the tail base and the hips. Check the others on your own video before using them, the tail tip above all.

## 2. In a rig the model has not seen, let the rat finder teach itself

In a new rig the rat finder can settle on a pump or a cable and stay on it, so that in the clip most
points are missing or sit on equipment. Try this first, because nobody has to label anything:

```bash
uv run rat-pose adapt MODEL --tracked RESULTS/*_summary.json --animal NAME --out MODELS/shared-2-RIG
```

Give it the results of one or two whole recordings from step 1 with different file names, made with the same `MODEL`. It takes the frames in which the model was
sure of the rat (an LED very confident, the tail base found, the two a usual distance apart), 50 by
default, and teaches the rat finder that the rat is there and the rest of the picture is background. It
takes a few minutes and prints in how many frames the model was sure. Then track a video with the new model into
another folder, such as `RESULTS-RIG`, and watch the clip again.

- In the two new rigs we tried, the rat was then found in 91 to 99% of frames, against 16 to 83% before,
  and the rig's other rats in 87 to 99.7%. A few sure frames in a hundred were enough.
- The points themselves are not taught. They were usable in 62 to 89% of cases afterwards, against 90 to
  99% with 50 labelled frames, so go on to step 3 if they are not good enough, with the new model.
- If the model is sure of the rat in no frame, it says so, and you label frames instead.

## 3. If it is not good enough, label a few frames

```bash
uv run rat-pose pick-frames PROJECT RESULTS/*_summary.json --frames 20
```

Give one result for each video: after step 2, those in `RESULTS-RIG`. Leave out the video that you keep to judge the
result by. This makes a DeepLabCut project with frames from your videos, half of them from doubtful moments. The points
are already drafted. Open `PROJECT/config.yaml` in DeepLabCut, go to *Label frames*, and correct **every** frame:

- Move points that are off, and delete points you cannot see.
- Delete an LED only if it really is out of sight: a missing LED teaches the model "not there". If you are
  unsure about another point, delete it.
- [labelling-guide.md](labelling-guide.md) says where each point goes.
- If you cannot tell the lights from their reflection, delete **every** point of that frame. It is then skipped.
- Save each video's labels. A video whose drafts are all as the model made them is refused in the next step. If you
  looked at them and nothing had to move, add `--checked` there.

Fifty frames are better than 20 where the model already works: with 20 or fewer, some choices of frames made such a
rat slightly worse. Where it fails, few can be enough: in one rat, ten frames under a slanted camera brought the hips
and tail base from under 10% right to about 90%, in the same recording.
Take frames from at least two videos, and from each rig you want to track. Keep one video out to judge the result.

**In a rig the model has not seen, do step 2 first.** If the rat finder is still on equipment after it,
the drafted points are of little use: place them yourself. Label the body as well as the LEDs, because
frames with labels on the head alone cannot teach the rat finder.

## 4. Adapt the model to your rat

```bash
uv run rat-pose adapt MODEL PROJECT --animal NAME --out MODELS/shared-2-NAME
```

An older lab project can be used too. Its hips lie on the flank, not on the haunch where this model puts them, so they are
left out, and so are `head`, `back` and `hoodBase`. The command says so. If you labelled the hips by today's
[guide](labelling-guide.md) in a project of your own, add `--new-hips`.

This takes a few minutes on a GPU and makes a new model folder. The recordings must still be where they
were when you picked the frames: the model compares each frame with the rest of its video. If they moved,
change their paths under `video_sets` in `PROJECT/config.yaml`. Track the video you kept out with both models and compare the two clips.
The new version is for that rat: do not assume that it is better for others.

Both parts of the model learn your frames: the rat finder, and the pose model that places the points.
In the new rig we tested, 10 frames of one rat brought the rat finder from 16 to 83% of frames to 89 to
99.5%, and 50 frames to 94.5 to 100%; the LEDs were then usable in 91% of frames or more. In rigs the
model knows, teaching the rat finder changed nothing. `--keep-finder` leaves it as it was.

## Keep the version with your tracks

The name of every result has the version of the model in it, such as `shared-2-4885245d`. The last part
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
  frames, as in a rig it has not seen: teach it that rig from its own tracks (step 2) or with labelled
  frames (step 4).
- `tailMid` in cleaned tracks is worked out, not read off: it is halfway along an arc through the tail's
  base, its tip and the model's own middle point. It is the model's point where an end is unsure or the tail
  curls past a half circle, the midpoint of base and tip where only the middle is unsure, and missing where the
  three points contradict each other.
- Points the model was not sure of are left out, and so are those that moved over half a body length a frame for up to
  half a second, even with unsure frames in between.
- Ignore `whiteLED`, `spine3` to `spine5` and the paws. The model had almost no labels for them.

Saved tracks use the body part names of Spyglass's Position V2. `hindJointL` and
`hindJointR` (the hips) have no name there yet. `head`, `hoodBase` and `back` are not saved: for the head, use the
middle of the two lights.
