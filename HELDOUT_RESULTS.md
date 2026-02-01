# Does a one-degree calibration bias change detection performance?

[Two-page research note](rotation_matters_heldout.pdf) · [Analysis plan](HELDOUT_PLAN.md) · [Reproduce the analysis](HELDOUT_REPRODUCTION.md) · [Threshold case study](heldout_results/spread/THRESHOLD_CASE.md)

**I found small changes in continuous 3D overlap. The AP40 changes at +1° depended on output precision and score sampling.** At −1° the main AP score stayed unchanged in both samples. At +1° exactly one fixed pair in each sample fell below 0.70 using the two-decimal export. Both crossings disappeared with full 3D precision. The viewing angle that was most sensitive to an imposed depth error showed no consistent amplification in actual predicted-box overlap across samples.

## What was held out

I used 403 original left-color PNGs in the [MonoDLE validation split](https://github.com/xinzhuma/monodle/blob/main/data/KITTI/ImageSets/val.txt). All were absent from its 3,712 training IDs. Drive 0014 includes its complete 235 validation frames, selected for the prevalence of near-front and rear views. The 45-drive sample uses up to four frames per drive, with 172 total and 20 drives providing matched cars. Frames without eligible targets still contribute false positives. The samples share four frames. Their results should be read separately.

The checkpoint is the public [MonoDLE release](https://github.com/xinzhuma/monodle). I implemented [Equation 4 of Rotation Matters](https://arxiv.org/html/2310.05366v1) with length along local x, predicted yaw and a fixed true +3° coordinate rotation. The test changes only the pitch used to orient the corners, leaving all network outputs fixed. I used a pure rotation homography, full oriented box intersection and a 940 × 282 crop. After the [training pilot](DETECTOR_PILOT.md) exposed a depth shift from enlargement, I chose the native-scale padded view for the held-out comparison. This differs from the paper's crop-trained setup.

## Calibration-only changes at fixed true pitch

| Sample | Exact AP40 | Δ at −1° | Δ at +1° | Δ at +1° with unrounded 3D fields | Median paired IoU change at +1° |
|---|---:|---:|---:|---:|---:|
| [Drive 0014](heldout_results/drive14/pitch_pad.json) | 1.63575 | 0 | −0.02533 | 0 | −0.000764 |
| [Across drives](heldout_results/spread/pitch_pad.json) | 7.14996 | 0 | +0.07606 | −0.01638 | −0.000680 |

AP40 changes are in percentage points. Each precision condition uses its own exact-pitch score as reference. AP matches are recomputed at every setting. 2D pairs are fixed at IoU ≥ 0.50 and used only for diagnostics. A 95% paired percentile interval over 1,000 drive resamples was [−0.464, +0.184] for the multi-drive +1° contrast. The −1° interval was [0, 0] because the same classifications persisted across the sampled drives. That result cannot establish equivalence. Repeated frames from a single drive do not support a drive-level interval.

![AP40 changes at ten biases and two output precisions](heldout_results/ap_sweep.png)

On drive 0014, [Object 001542](heldout_results/drive14/example.png) moved from 0.700446 to 0.699364 IoU. At full precision it started below the cutoff and remained there. In the multi-drive sample [Object 000335](heldout_results/spread/example.png) went from 0.701504 to 0.699421. At full precision it remained above. In this second sample the evaluator selected a higher final score cutoff after losing that low-scoring match, raising AP40. The [score trace](heldout_results/spread/THRESHOLD_CASE.md) explains the arithmetic and the effect of an ignored label. I added that diagnostic after seeing the sign reversal.

## Testing the viewing-angle hypothesis on the same annotations

For each pair I linked its original annotation to the [controlled depth experiment](DEPTH_SENSITIVITY.md). The left quantity asks how much less optical depth error the box can tolerate at 0.70 IoU with a +1° bias under idealized geometry. The right quantity asks how much the actual detection’s overlap changes at its own center, size and yaw. The 5° split was chosen after inspecting validation annotations. It was fixed before this detector evaluation.

| Sample and angle from car length | Matched / eligible | Median tolerance lost | Median absolute IoU change | Crossings at +1° |
|---|---:|---:|---:|---:|
| [Drive 0014](heldout_results/drive14/aspect_summary.csv), under 5° | 224 / 233 | 17.29 mm | 0.000837 | 0 |
| Drive 0014, 5° and above | 201 / 224 | 2.03 mm | 0.000684 | 1 lost |
| [Across drives](heldout_results/spread/aspect_summary.csv), under 5° | 17 / 19 | 16.21 mm | 0.000475 | 1 lost |
| Across drives, 5° and above | 93 / 96 | 2.73 mm | 0.000704 | 0 |

![Matched geometric and detector sensitivities](heldout_results/comparison.png)

The under-5° group had a larger median absolute IoU change in drive 0014 and a smaller one across drives. The latter group contains only 17 pairs from eight drives. The geometric depth allowance alone cannot tell us how many detections are already close to the scoring threshold.

## Separating input changes from calibration bias

| Condition | Drive 0014 AP40 | Across drives AP40 |
|---|---:|---:|
| Untouched images | 5.276 | 20.107 |
| Level, padded | 5.447 | 13.075 |
| Tilted, padded, correction disabled | 1.646 | 7.787 |
| Tilted, padded, exact correction | 1.636 | 7.150 |
| Enlarged crop, level or tilted | 0 | 0 |

Exact correction did not improve on disabling it here. Rotation order, crop and the interpretation of target yaw matter. The controlled study shows that yaw and pitch generally do not commute. The original method's training and evaluation choices are not available in the public baseline. These results cannot establish the effectiveness of the authors' implementation.

The original fields include 507 and 149 eligible annotations respectively. The four crop conditions share 457 and 115. The level-to-tilted change includes the detector’s response to new pixels. Across the 414 and 106 annotations matched in every view, the enlarged level crop biased median signed depth by −9.125 m and −5.745 m, compared with −1.16 m and −0.09 m at native scale with padding. Both conditions have different boundary context. Black padding is itself a distribution shift.

When I replaced only predicted geometric centers with transformed label centers at exact pitch, 55 / 425 became 420 / 425 above 0.70 for drive 0014, and 26 / 110 became 99 / 110 across drives. This diagnostic uses privileged positions in all three coordinates. It cannot estimate AP or separate depth from lateral and vertical errors. [Drive 0014 diagnostics](heldout_results/drive14/diagnostics.json) · [Multi-drive diagnostics](heldout_results/spread/diagnostics.json)

## Reproducibility and limits

All 2,015 image-view predictions are cached. MonoDLE’s reference threshold selection, matching and AP functions agreed on 46 view/angle comparisons given the same overlaps and ignore masks. Independent intersection by plane triples agreed with face clipping within 6 × 10⁻¹⁵ on 2,775 comparisons. Replaying the cache in the pinned inference environment regenerated all ten score summaries byte for byte. With system NumPy, some median overlaps and percentile endpoints differed below 10⁻¹⁵. AP and crossing counts were unchanged. [Numerical checks for drive 0014](heldout_results/drive14/checks.json) · [Checks across drives](heldout_results/spread/checks.json)

This subset cannot confirm native parity for the full 3,769-frame release or establish a safe real-world mounting tolerance. A useful discussion with Prof. Im would clarify the local box axes, rotation order and overlap calculation used in the paper, then test whether those choices affect the observed separation between geometric depth allowance and thresholded detector metrics.
