# What SLEAP recommends, and what it means for a shared rat model

Read on 2026-12-18, before writing any SLEAP code, the same way DeepLabCut's advice was read before the
DeepLabCut model was trained. Versions read: SLEAP 1.6 documentation, sleap-nn 0.3.5 (the PyTorch training
and prediction package; documentation and installed source), sleap-io 0.9.6, and the SLEAP paper
(Pereira et al. 2022, Nature Methods, doi:10.1038/s41592-022-01426-1). Each line says where it comes from:
**docs** (docs.sleap.ai), **nn** (nn.sleap.ai), **paper**, **forum** (a maintainer's reply in the SLEAP
GitHub discussions), **source** (read in the installed package) or **ours** (measured on our frames).

The aim is a SLEAP model built the way SLEAP's authors build theirs, on the same frames and judged by the
same held-out rats and rigs as the DeepLabCut model. It is not a port of the DeepLabCut recipe.

## What they recommend

| Topic | SLEAP's advice | Source |
| --- | --- | --- |
| Kind of model | One animal that is "consistently small (well under half the frame, in every frame)": top-down, which is two models, one that finds the animal's centre and one that places the points in a crop around it. "Single mouse, small in a large arena" is their own example. | nn, models page |
| Which body point centres the crop | Name a reliable body part (`anchor_part`) in place of the middle of the visible points. If it is missing in a frame, a fallback (`centroid_fallback`) is used. | nn; source |
| Crop size | A fixed square in image pixels, large enough for the whole animal: the 95th percentile of animal size plus 10 to 20%. Left empty, it is sized from the largest labelled animal. | docs, instance size guide; source |
| Animals of different sizes | "Consider using a larger crop size or filtering your training data." A crop cut to the animal's box and resized (`crop_mode: bbox`) arrived in 0.3.5, is marked experimental, and needs their experimental box detector as the first model. | docs; forum; source |
| Finding the centre | The centre model can run on a shrunken image (`preprocessing.scale`), and a wide target blob is fine for it. | nn |
| Network | Their old default is a UNet trained from nothing, sized so that what one output pixel can see (the receptive field) is about as large as the animal. | nn; paper |
| Starting weights | The paper found pretrained networks no better than the best UNet from nothing. The newer sleap-nn guide found the opposite on its own tests, "every pretrained backbone beat a UNet trained from scratch with the same budget", and recommends starting from a pretrained network (ConvNeXtV2 nano as the default). One seed per test. | paper; nn, pretrained guide |
| Images varied in training | Rotation and scale are on by default (±15° and 0.9 to 1.1). For a camera overhead: rotation ±180°. Brightness and contrast: "enable if test videos have different lighting"; off by default, as are noise and mirroring. | nn, training guide and data settings |
| Training length | Learning rate 1e-4 with Adam, halved when the validation loss stops improving (patience 5), stopping after 10 epochs with no improvement, at most 100 epochs. An epoch is at least 200 batches. | nn, trainer settings |
| Hard points | Extra weight on the worst points (`online_hard_keypoint_mining`) is off by default: "enable for skeletons with many joints". | nn |
| Validation | A random 10% of frames unless a validation file is given (`val_labels_path`). | nn |
| Hidden body parts | Do not guess. Mark the point not visible; "the position doesn't matter", and the model is "trained to predict a low confidence score for that example". | docs, correcting predictions |
| Skeleton | "Choose nodes that will be easy to locate in new images"; start with 5 to 10. One skeleton for a project. | docs, skeleton design |
| Label sets with different skeletons | Not supported in one project. The maintainers' advice is separate models. | forum |
| How many frames | At least 50 to 100, good at 200 to 500, better at 1,000 or more. The paper: 90% of peak accuracy by 200 labelled frames for flies and mice. | nn, FAQ; paper |
| Which frames | Diverse ones, then the failures: "correcting 100 frames where the model is currently failing will help more than adding 500 easy ones." | nn; forum |
| Frames with no animal | A frame marked as empty teaches the centre model to stay quiet; start with 10 to 20% of them, with varied backgrounds. Unlabelled frames are never treated as empty. | nn, negative frames guide |
| A new animal or session | Start a new training from a trained model's weights (`pretrained_backbone_weights`, `pretrained_head_weights`). No advice on learning rate, length or number of frames. For adding rounds of labels to the same project they prefer training again from nothing. | nn, resume guide; forum |
| Judging a model | Distance in pixels (50th, 90th, 95th percentile), share of points within a few pixels, whether a point was rightly called visible, and their overall score (OKS). With hidden parts or small animals, "rely on pixel error and visual overlays". | nn, evaluation guide; forum |
| One model for many rigs | No guide and no test of it. The paper argues for the opposite: small "specialist" models for the "low variability typically found in scientific data", against a "generalist" model as "a substantially harder task". | paper |
| Loading the data | Worker processes only with cached images (`data_pipeline_fw`); without the cache, zero workers. | nn |

## Where our data does not fit their assumptions

**Their skeleton is one list of points, all labelled or marked hidden. Ours is not.** In the 27,429 frames
of the release, a point that is not placed is almost never marked hidden (100 points in all); it was simply
never labelled by that project (ours).

| Point | Frames with it placed |
| --- | --- |
| greenLED, redLED_C | 93% each (97% have at least one) |
| tailBase | 81% |
| head, back | 27% |
| tailTip | 16% |
| hindJointL, hindJointR | 13% |
| tailMid | 11% |
| spine1, spine2, ears, nose, hoodBase | 5 to 8% |

SLEAP trains a missing point as "not there" (source: the loss is a plain squared error against an empty
target). Fed our labels as they are, it would learn that the tail tip is absent in 84% of frames. DeepLabCut
let us say "not labelled, do not learn from this", and that is the rule the shared model was trained with.
SLEAP as we installed it (sleap-nn 0.3.5) has no such setting. The 0.4 pre-releases do (read 2026-12-22,
not run): each point carries a `labeled` and a `visible` flag, and `data_config.node_loss_mask`, on by
default, gives an unlabelled point no loss while a hidden one is trained as absent
(nn.sleap.ai/v0.4.0a7/guides/partial-labels). That is the rule the shared model is trained with, so SLEAP
could learn from all our frames and not only the fully labelled ones. 0.3.5 is still the version a plain
install gives.

**Their crop is a fixed number of pixels. Our rats are not a fixed size.** In frames with a tail tip, the
median length of a rat runs from about 110 pixels in one rig to 260 in another, and the 95th percentile over
all such frames is 235 pixels (ours). A crop sized for that by their rule is about 270 pixels across, and a
rat from the smallest rig covers about a sixth of its area. The crops we ran were larger still, 688 pixels
for three points and 592 for six: SLEAP first enlarges small frames to the size of the largest, up to 4
times, and a crop centred on the tail base must reach twice as far as one centred on the body.

**They do not claim what we are after.** Nothing in SLEAP's material tests one model across rigs, and there
is no shared starting model for rodents seen from above. That part would be our own work, as it was with
DeepLabCut, where the starting model made no measurable difference after 30 epochs.

## What following SLEAP would look like here

1. **Top-down, two models**, as they advise for a small animal in a large frame.
2. **The skeleton question, three ways, compared on the held-out rats and rigs:**
   - *Core skeleton.* greenLED, redLED_C and tailBase, the points nearly every project labelled. All three
     are placed in 20,066 of the 27,429 frames. This is their advice read plainly: few points, easy to
     find, one skeleton. It gives head position and direction, not the body or tail.
   - *Full skeleton on fully labelled frames only.* Their "filter your training data". About 4,750 frames
     from 46 rats and 11 rigs have body points, but only 6 frames have every point; 2,731 have a light, the
     tail base, the tail tip and both hips. No frame from the fork track, the maze or the hex maze has a
     tail tip.
   - *Full skeleton with the gaps filled.* The DeepLabCut model places the points a project did not label,
     and SLEAP trains on the completed frames. One model with the tail, at the price of teaching SLEAP the
     other model's mistakes. Their documentation does not train on uncorrected predictions, so this is our
     departure from it, and the reason to compare it with the two above.
3. **Crop centred on a named point** with their fallback, and a crop sized by their rule from our frames.
   The frame is first shrunk for the centre model, as they suggest.
4. **Rotation ±180°, scale varied more widely than their default** (our rats differ by more than 10%),
   brightness and contrast on (our rigs differ in lighting). Mirroring off: the red and green lights are
   not mirror images of each other.
5. **A pretrained network against a UNet from nothing**, since their two sources disagree. The pretrained
   ones need the package's `backbones` extra.
6. **Our own validation rats** given as the validation file, not their random 10%, so that validation
   frames never come from a rat in training.
7. **Scored twice:** by our usable and wrong measures, to compare with DeepLabCut, and by SLEAP's own
   evaluation (pixel distance and visibility), which is what a SLEAP user will look at.
8. **Adapting to a new rat** from the trained weights, with the learning rate and length chosen by test.

## What is outside SLEAP's practice and we would keep anyway

The dataset, the split by rat and rig, the scoring, and the checks of a track over time. None of them
depend on the tool.

## What we measured

Trained and scored on 2026-12-18. The settings came from SLEAP's own generator (`sleap-nn config --auto`);
each change below is one of their documented options, and nothing was filled in by the DeepLabCut model.
Train and validation rats are the shared model's; the test rats and rigs had already been looked at once for
the DeepLabCut model, so every figure for them here is after the fact. One training run per row; two rows
are the same settings with a different seed, and they show how far one run can be trusted.

The figure is the share of labelled points that can be used when 5% of the reported ones are allowed to be
wrong, on the same frames and points for both tools. DeepLabCut is the scored model `final_both`.

**Three points** (greenLED, redLED_C, tailBase; 15,945 training frames):

| Model | Validation rats | New rats | New rigs |
| --- | --- | --- | --- |
| DeepLabCut | 96.2% | 92.7% | 61.5% |
| Whole-frame, generator's settings | 84.7% | 83.8% | 56.7% |
| Whole-frame, lighting variation and empty frames | 82.0% | 88.4% | 65.4% |
| Whole-frame, the same with longer patience | 86.5% | 89.8% | 56.9% |
| Whole-frame, longer patience, second seed | 89.6% | 90.4% | 61.4% |
| Whole-frame, the same with a pretrained network | 81.8% | 84.8% | 63.0% |
| Whole-frame, pretrained network, longer patience | 89.9% | 92.8% | 50.1% |
| Centre + crop, generator's settings (stopped by hand at epochs 23 and 17) | 80.1% | 80.0% | 36.9% |
| Centre + crop, lighting variation and empty frames | 80.1% | 78.9% | 23.9% |
| Centre + crop, lighting variation only, wider crop target, longer patience | 89.1% | 85.9% | 43.9% |

**Six points** (the three above, tailTip and both hips; 2,036 training frames, none from the three test
rigs, which have no tail tips):

| Model | Validation rats | New rats |
| --- | --- | --- |
| DeepLabCut | 92.6% | 96.4% |
| Whole-frame, lighting variation and empty frames | 52.5% | 74.5% |
| Whole-frame, the same with longer patience | 64.9% | 82.6% |
| Whole-frame, longer patience, second seed | 76.0% | 89.3% |
| Whole-frame, longer patience, extra weight on the worst points | 60.9% | 82.8% |
| Centre + crop, generator's settings | 34.2% | 36.7% |
| Centre + crop, wider crop target, longer patience | 65.8% | 83.2% |

What the runs showed:

- **One run is not enough to compare two settings.** The same settings with another seed moved the
  six-point model by 11 points on validation rats and 7 on new rats, and the three-point model by 3, 1 and
  4.5 (new rigs). The seeds also stopped at very different lengths (46 and 83 epochs; 55 and 40). So a
  six-point difference under about 10 points, or a three-point one under about 5, is not a finding. The
  points below say which comparisons clear that and which do not.
- **DeepLabCut is ahead on rats in known rigs, and SLEAP is not shown ahead anywhere.** On three points
  the best SLEAP runs are 7 to 14 points behind on validation rats and 2 to 4 behind on new rats. On new
  rigs the whole-frame runs with empty frames score 56.9, 61.4 and 65.4% against 61.5%: level, within the
  spread. On six points DeepLabCut leads every run by at least 17 and 7 points.
- **The generator picks a whole-frame model for our frames**, not the centre + crop pair their guide
  describes for a small animal in a large arena. On new rigs the whole-frame runs are the better of the two
  by about 20 points. That compares the generator's settings for each, not the two kinds of model: the crop
  model was centred on the tail base, the hardest point and at one end of the rat, where their guide asks
  for a part near the centre, and its network sees about 76 pixels at once against a rat of about 140.
- **The lights are easy, the body is not.** Every SLEAP model places the lights within 1 to 2 pixels at the
  median. The tail base is usable (confidence 0.5) in 6 to 70% of frames, against 51 to 88% for DeepLabCut.
- **The generator stops training too soon.** It sets early stopping and the halving of the learning rate to
  the same patience, 5 epochs, so training ends before the rate is ever lowered. Their trainer guide says to
  stop after 10. With 10 the rate was halved two to four times and training ran two to four times longer.
  Both longer runs beat the one short run on validation rats and new rats: by 12 to 23 and 8 to 15 points
  on six points (spread 11 and 7), by 4.5 to 7.6 and 1.4 to 2 on three (spread 3 and 1). Both are lower on
  new rigs, by 4 to 8.5 (spread 4.5). The short setting has one run, so longer training probably helps on
  rats in known rigs, and whether it costs anything on new rigs is not settled.
- **The crop model's default target is too narrow for body points.** With a blob of 2.5 pixels the six-point
  crop model never learned the hips, tail base or tail tip (peaks under 0.1, tail base 340 pixels off). With
  5 pixels and the longer patience it did. The two were changed together, so which one matters is not known.
- **Empty frames break the centre model and not the whole-frame model.** With lighting variation and 129
  empty scenes (about 10% of what is shown in an epoch) the whole-frame model scored 9 points higher on new
  rigs in one run and 0 to 5 higher in the two longer ones, so a gain is not established, and which of the
  two changes would be behind it is not separated. It still reported a rat in 98 to 99% of those frames. The centre
  model trained with them reported no rat in half the new-rig frames (49.9% of frames with any point; 95.9%
  with lighting variation alone, 95.0% with neither). Our empty frames are not what their guide describes:
  they are the typical picture of a video and no real frame, 129 pictures nearly all from two groups of
  rigs, each shown 14 times, and none in validation. Their guide asks for real, varied frames. So this
  shows what these pictures do, not what empty frames chosen their way would do.
- **A pretrained network, in one run, scored higher on rats in known rigs and lower on new rigs**
  (ConvNeXtV2 nano, whole-frame).
  With the generator's patience the run ended at epoch 9 and showed nothing. With the longer patience (38
  epochs) it reached 92.8% on new rats, level with DeepLabCut and 2.4 to 3 points above the two seeds of
  their own network, mostly from the tail base (81% usable against 70 and 71%). On new rigs it fell to
  50.1%, 7 to 11 points below those seeds, with the tail base usable in 19% of frames against 32 and 37%.
  Both gaps are larger than the spread between seeds, but the pretrained run is one seed, its output is at
  half the resolution of the other runs, and it did not use the schedule their pretrained guide tests
  with. So it is a lead, not a finding. As the crop model it added 9 points on validation rats and 5 on
  new rats, about what the wider target and longer patience added.
- **Nothing tried has raised the new-rig score by more than the spread.** The new-rig set is three rigs
  of one kind, so this says little about why.
- **Extra weight on the worst points showed no gain** on six points (60.9 and 82.8% against 64.9 and 76.0%,
  82.6 and 89.3% for the two seeds without it).
- **Whole-frame and centre + crop are level on six points** (64.9 to 76.0% and 82.6 to 89.3% against 65.8
  and 83.2%). The whole-frame lead on new rigs, three points, is larger than the spread.
- **Their own evaluation flatters a model that stays quiet.** It measures distance only on the points a
  model reports, so the centre + crop pair shows a median of 1.4 to 2.3 pixels while reporting 78 to 92% of
  the visible points. Read their visibility recall beside their distances.
- **Six points cost most of the data.** Only frames with every one of the six can be used, 2,036 against
  15,945, and none from the whole-room test rigs. This, not the tool, is the first thing to fix for a body
  model in SLEAP: more frames with the tail tip and hips labelled.

Not yet tried: sigma and patience separately, a second seed for the centre + crop pair, adapting to a
new rat from the trained weights, and from the plan above the wider size variation and top-down as the
main model with their own settings for it.
Reproduce with `scripts/sleap_labels.py`, `records/scripts/sleap/train.sh` and
`records/scripts/sleap/score.py`; the runs and their settings are in `records/log.md`.

### Runs of 2026-12-19: the crop centred on the body, wider size variation

The second reader's gaps, tried on three points. Every run has lighting variation, patience 10 and no empty
frames unless said. "Body-centred" puts the crop's centre at the middle of the box around the labelled
points (`centroid_method=bbox_center`, no anchor part) for both the centre model and the crop model, with a
crop of 352 pixels and a target of 5. "Wide" is size variation of 0.6 to 1.4, where the generator gives 0.9
to 1.1. Frames with any point is the share of new-rig frames where the model reports anything.

| Model | Validation rats | New rats | New rigs | New-rig frames with any point |
| --- | --- | --- | --- | --- |
| Centre + crop on the tail base (the last row of the table above) | 89.1% | 85.9% | 43.9% | 85.6% |
| The same, centre model with patience 10 | 90.4% | 87.8% | 46.1% | 82.9% |
| Body-centred | 90.8% | 82.0% | 65.5% | 95.6% |
| Body-centred, second seed | 89.7% | 88.8% | 26.6% | 55.1% |
| Body-centred: first seed's centre model, second seed's crop model | 89.7% | 81.6% | 62.1% | 95.7% |
| Body-centred: second seed's centre model, first seed's crop model | 91.2% | 88.0% | 26.5% | 54.2% |
| Body-centred, wide | 91.7% | 87.2% | 66.5% | 94.3% |
| Body-centred, wide, deeper crop model (`max_stride=32`) | 85.7% | 85.5% | 61.5% | 95.4% |
| Whole-frame, empty frames, wide | 87.0% | 90.1% | 66.1% | 98.7% |

DeepLabCut's scored pose model on the same new-rig frames: 61.5% behind the scored finder, 73.0% and 81.3%
behind finders retrained without and with more variation (none of the three saw these rigs), 91.1% behind
the released finder, which trained on them.

- **The centre model decides the new-rig score, and it is not stable between seeds.** The same settings
  gave 65.5% and 26.6%. Swapping the halves shows which one: with the first seed's centre model the pair
  scores 65.5 and 62.1% whichever crop model follows, with the second seed's 26.6 and 26.5%. The second
  centre model reports nothing in 45% of new-rig frames (54% of fork-track frames).
- **Validation does not show it.** The centre model that fails on new rigs is the better one on validation
  rats (recall 0.99 against 0.96, precision 0.97 against 0.95) and on new rats (88% against 82% for the
  pair). It trained for 38 epochs, the other for 26; the wide one trained for 39 and did not fail, so
  length alone is not the cause.
- **So centring on the body is a lead, not a finding.** Two of three centre models with it reach 65 to
  67% on new rigs, against 44 to 46% for two with the tail-base anchor; the third reaches 27%. Three runs
  cannot say how often a centre model fails.
- **Wide size variation is a lead for the whole-frame model**: 66.1% on new rigs against 56.9 and 61.4% for
  its two seeds, 4.7 above the better one where they differ by 4.5, with more wrong points (3.6% against
  1.5 and 2.0% at confidence 0.5).
- **A deeper crop model and a longer-trained tail-base centre model show no gain.**
- **DeepLabCut stays ahead everywhere measured**, including new rigs once its finder has more variation
  (81.3% against 66%).

### Runs of 2026-12-25: six points, all labelled, trained longer

1,053 training frames with all six points placed or judged hidden, scored on the 13 unseen rats of the final
test (scored before, so this ranks models). Every run varies light and size (0.6 to 1.4) and has no empty
frames. "Longer" is 1,000 steps an epoch instead of 264, with patience 10; "pretrained" is ConvNeXtV2 nano.
Commands: `records/scripts/sleap/full_runs.sh`, `long_runs.txt`, `pair_runs.sh`, `full_score.py`.

| Model | Seeds | Lights (of 413) | Hips + tail base (of 523) | Tail tip (of 143) |
| --- | --- | --- | --- | --- |
| Whole-frame | 2 | 397, 400 | 71, 77 | 0, 1 |
| Whole-frame, longer | 1 | 408 | 283 | 67 |
| Whole-frame, longer, pretrained | 2 | 407, 409 | 357, 360 | 103, 103 |
| The same, with 82 frames where it fails | 2 | 399, 405 | 298, 358 | 62, 101 |
| Centre + crop on the body, longer, pretrained | 2 | 406, 409 | 397, 355 | 105, 90 |
| DeepLabCut, whole-frame (`next_whole_vary`) | 2 | 406, 407 | 421, 420 | 108, 111 |

- **Train long enough before judging anything.** The first runs stopped with a third of the hips wrong on their
  own training frames. Longer training brought most of the gain, the pretrained start the next part.
- **On the lights SLEAP equals DeepLabCut.** On hips and tail base it stays behind.
- **Centre + crop is not shown to be better.** One seed led by 37 points, the other did not. The centre model
  again differs between seeds in a rig it does not know: one finds nothing in 23 of the 24 frames of
  the infrared rig, which no DeepLabCut model of ours knows either.
- **One round of labelling its own failures did not help.** The 82 frames are mostly ones where the rear can
  hardly be seen: labellers matched people's tail base in 73% and called 45% of the points hidden. One of
  the two runs also trained badly, so this does not show that such frames do harm.

## What a second reader found

An independent review on 2026-12-19 built its own list of SLEAP's advice from their documents and checked
the saved settings of every run. Where we had followed the generator, the generator often departs from
the written advice. Confirmed against the run settings:

- **The centre + crop runs do not test SLEAP's top-down advice.** The crop is centred on the tail base,
  the default target is 2.5 pixels and the crop network is shallow. An anchor near the centre of the rat,
  or the LEDs with a fallback, and a deeper crop network were never tried.
- **Size variation stayed at 10%** in every run, against rats that differ 3-fold between rigs after SLEAP
  matches the frame sizes. Brightness and contrast variation, where on, was also 10%.
- **No centre model, and no crop model with the default target, trained with the longer patience.** The
  smallest improvement that counts (`min_delta`) is 1e-6 in the generated settings against 1e-8 in the
  trainer's own default.
- **No round of labelling SLEAP's own failures,** which is the centre of their method. (One was
  done on 2026-12-25, see above.)

Reported by the reviewer and not checked by us: their overall score (OKS) at default settings puts a 2
pixel error on three points below 0.5 in 28% of validation frames, so it should not be read for this
skeleton; and four sentences we attribute to the forum above (among them "correcting 100 frames") could
not be found again.

## Limits of this reading

The quick start, command reference, tracking, tiling and export pages of sleap-nn were not read. The
paper was searched for label counts, receptive field, pretrained networks and generalisation, not read end
to end. The measurements above are one run each, apart from the two pairs of seeds.
