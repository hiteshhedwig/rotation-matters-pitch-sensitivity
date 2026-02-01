# Why can losing a match raise AP40?

On the [45-drive validation sample](../spread_frames.csv), the public MonoDLE checkpoint produced 26 true positives on the tilted, padded images at exact pitch and 25 with a +1° bias. The evaluator returned **7.14996 and 7.22601 AP40**, respectively. The point estimate increased by 0.07606 percentage points. The paired drive bootstrap interval spans −0.46431 to +0.18352 points. This is a small-sample measurement effect. It provides no reason to bias a camera calibration.

## Which object changed?

For Object 000335, KITTI line 6, the acute aspect angle is 3.66°. I selected the pair closest to the threshold among +1° crossings as specified in the [plan](../../HELDOUT_PLAN.md). It was the only pair that crossed when using the exported fields, including all pairs used by AP matching. Ground truth and the predicted center, dimensions, yaw, 2D box and score were identical across pitch settings.

| 3D fields | Exact pitch | +1° bias | Above 0.70 at +1° |
|---|---:|---:|---|
| MonoDLE export | 0.701504 | 0.699421 | No |
| Decoder values before rounding | 0.703211 | 0.700863 | Yes |

![Matched detection at two precisions](example.png)

## Sampling the precision–recall curve

The [released evaluator](https://github.com/xinzhuma/monodle/blob/main/lib/datasets/kitti/kitti_eval_python/eval.py) samples cutoffs from true-positive scores and interpolates precision. With a small number of true positives, the chosen cutoffs can change even when recall drops by just one object. The [complete trace](ap_trace.json) gives all scores, interpolated precision values, accepted counts, and pairs crossing 0.70.

In this case, at any given cutoff, the biased setting has either the same number of true positives or one fewer, and either the same number of false positives or one more. The first nine selected cutoffs stayed fixed. The last cutoff moved from 1.05 to 1.88, changing its interpolated precision from 0.15476 to 0.18519. The difference in this single bin accounts for the AP increase.

| Diagnostic | Change in percentage points |
|---|---:|
| Apply +1° with the exact-pitch cutoffs held fixed | −0.01488 |
| Then allow the cutoff selection to change | +0.09094 |
| Net change using the released sampler | +0.07606 |

The fixed-cutoff calculation is a diagnostic. The main AP results use the release's own cutoff rule, re-evaluated at every bias. Only ten of the 41 precision slots were filled, including slot zero which AP40 excludes. The rest contribute zero.

## What changes before rounding?

With full precision for center, dimensions and yaw, and unchanged rounded scores and 2D boxes, AP40 changes from 6.72272 to 6.70634. Object 000335 stays above threshold. A different prediction on Object 001206, with a score of 4.61, moves from 0.700050 to 0.697953 against an ignored car with occlusion level 2. The car stops absorbing that prediction. Total true positives stay at 25 while false positives rise from 175 to 176. This explains the −0.01638 point change despite zero crossings in the fixed set of eligible 2D pairs.

Recompute with `python3 ap_trace.py spread` after the [held-out analysis](../../HELDOUT_REPRODUCTION.md). The script compares the score trace against each stored AP result.
