# Camera pitch uncertainty in monocular 3D detection

[Read the held-out research note](rotation_matters_heldout.pdf) · [Results and controls](HELDOUT_RESULTS.md) · [Why AP rose after losing a match](heldout_results/spread/THRESHOLD_CASE.md)

How does a persistent error in the relative pitch supplied to the heading compensation in [Moon, Bae and Im, *Rotation Matters*](https://arxiv.org/html/2310.05366v1) affect box geometry and detector performance? I use a fixed +3° source-to-target coordinate rotation and vary only the angle supplied to the corner rotation. The study separates controlled geometry, a training pilot and held-out predictions.

**On two held-out samples, a ±1° pitch bias changed AP40 by less than 0.08 percentage points.** At +1°, each sample lost one match at the 0.70 overlap threshold using MonoDLE’s two-decimal export. Neither crossing persisted when I kept the decoded 3D values at full precision.

![A KITTI car with projected 3D boxes and a plot showing how rounding changes whether its IoU crosses 0.70](heldout_results/spread/example.png)

In the 45-drive sample, losing the match shown above raised AP40 because the evaluator changed its final score cutoff. The [case study](heldout_results/spread/THRESHOLD_CASE.md) traces the calculation.

## Experiments

| Experiment | Evidence | Result at +1° supplied pitch bias |
|---|---|---|
| [Fixed centers](KITTI_AUDIT.md) | 7,874 KITTI Moderate car annotations | Median corner displacement of 1.93 cm from the exact-pitch output |
| [Imposed depth error](DEPTH_SENSITIVITY.md) | Same annotations, fixed center pixel | Median loss of 2.75 mm in depth tolerance at 0.70 IoU |
| [Trained MonoDLE pilot](DETECTOR_PILOT.md) | 51 training-drive frames, 130 matched boxes at native scale on tilted images | Median paired IoU change of −0.00065 and zero threshold crossings |
| [Held-out MonoDLE](HELDOUT_RESULTS.md) | 403 unique KITTI validation images in two overlapping samples | AP40 changed by −0.025 points on drive 0014 and +0.076 in the 45-drive sample. Each sample lost one fixed pair at 0.70 only after rounding. |

The pilot misses the near-front and near-rear views where the controlled depth experiment showed its largest changes. The [follow-up](HELDOUT_RESULTS.md) tests those views on held-out images. It covers a subset of the 3,769 validation frames. The pilot uses the public MonoDLE release and a separate oriented 3D overlap implementation. It cannot establish a hardware calibration tolerance or reproduce the original paper's model training.

## Reproduction guide

1. The [original plan](RESEARCH_PLAN.md) defines the coordinate conventions and primary contrasts. Run `python3 geometry.py` for a synthetic example without KITTI.
2. The [annotation audit](KITTI_AUDIT.md#reproduce) explains the validation split, frame mapping and two required KITTI ZIPs. The [depth protocol](DEPTH_SENSITIVITY.md#measurement-and-verification) adds the search for the 0.70 boundary.
3. The [pilot instructions](DETECTOR_PILOT.md#reproduce) cover inference, cached analysis, report generation and numerical verification. Input hashes and software versions are in the [manifest](detector_results/preview_51/manifest.json). The project contains no model weights or source videos.
4. The [held-out plan](HELDOUT_PLAN.md) records the samples, hypotheses and selection rules. [Reproduction instructions](HELDOUT_REPRODUCTION.md) cover the PNGs, fresh inference, verification and report. The [original pilot note](rotation_matters_research_note.pdf) remains available as a separate document.

## Sources and attribution

The study builds on [Moon, Bae and Im (2023)](https://arxiv.org/abs/2310.05366) and uses the public [MonoDLE implementation and checkpoint by Ma et al. (2021)](https://github.com/xinzhuma/monodle). The original training images, source archives and model weights are excluded.

The [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) is by Andreas Geiger, Philip Lenz, Christoph Stiller and Raquel Urtasun. KITTI-derived data and image adaptations in this repository, including cropped, rotated and annotated views in the figures and reports, are distributed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). See [KITTI Object](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) and [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) for the source datasets.
