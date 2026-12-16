# Can Claude draft the labels?

Claude labelled 100 training frames from crops, without seeing the human labels. The frames cover
many rats and rigs and were not used to write the [guide](../records/labelling-trial/guide-as-used.md). An earlier
25-frame pilot showed that `spine2` and the hip were badly defined, and the guide was corrected once
before this test. Instructions not to open the human labels were not technically enforced.

A point is right if it is within a tenth of a body length of the human one. The pass mark, set
beforehand, is 90%. Intervals are from resampling frames.

| Point | Compared | Right | 95% interval |
| --- | --- | --- | --- |
| greenLED, redLED | 99, 99 | 100%, 100% | |
| nose | 26 | 96% | 88-100 |
| spine1 | 44 | 95% | 88-100 |
| hindJointL, hindJointR (hip) | 84, 83 | 92%, 86% | 86-97, 78-93 |
| earL, earR | 71, 63 | 90%, 84% | 83-96, 75-92 |
| tailBase | 96 | 85% | 79-92 |
| tailTip | 92 | 85% | 78-92 |
| hoodBase | 39 | 85% | 72-94 |
| tailMid | 50 | 78% | 67-89 |
| spine2 | 44 | 75% | 62-87 |

Over all 891 placed points, 89% were right, 6 were off by more than a quarter of a body length, and
left and right were never swapped. Fork maze was best (93%), sleep box worst (82%). For scale, when
the lab relabelled its own frames, tail base agreed 97% of the time and tail tip 78%. Those people
could often see the first label, so that is a best case.

## Which drafts need checking

| Check points with confidence below | Share to check | Mistakes caught | Right among the rest |
| --- | --- | --- | --- |
| 0.7 | 30% | 59% | 94% |
| 0.8 | 53% | 81% | 96% |
| 0.9 | 75% | all | 100% |

## Not answered

- **Paws.** Only a few of these frames have a human paw label.
- **Hidden points.** Old projects do not say why a point is blank, so calling a point hidden could
  not be scored. Claude called 10 of 36 noses hidden that a person had placed.
- **Hard frames.** Trial frames have at least four human labels, so frames with covered LEDs or
  strong reflections are rare here.
- Whether drafting a frame twice finds mistakes better than confidence does. It was planned and
  left out to save tokens.
