# How does 1° of pitch bias affect 3D detection?

![Five projected MonoDLE 3D boxes on KITTI frame 004708, with predicted depths from 10.7 to 43.9 metres.](docs/figures/street.png)

[**Two-page research note**](rotation_matters_heldout.pdf) · [Results](HELDOUT_RESULTS.md) · [Reproduce](HELDOUT_REPRODUCTION.md) · [Original paper](https://arxiv.org/abs/2310.05366)

**A ±1° pitch bias changed 3D AP40 by less than 0.08 percentage points in both samples.** I tested the heading correction from *Rotation Matters* on 403 KITTI validation images. I simulated +3° of camera pitch, ran the monocular detector MonoDLE once per view, and varied only the pitch used to orient the box corners.

## How rounding flips a match

![At +1° bias the same car scores 0.70086 IoU at full precision and 0.69942 after its box parameters are rounded. The cutoff is 0.70.](docs/figures/threshold.gif)

At +1°, rounding the predicted 3D box parameters to two decimals pushes this car below the 0.70 cutoff. Losing that match **raised** AP40 in the 45-drive sample because the evaluator changed its last score cutoff.

[See the car and score calculation](heldout_results/spread/THRESHOLD_CASE.md) · [Still frame at +1°](docs/figures/threshold.png)

## Which views are most sensitive?

![Front and rear views lost more depth tolerance in the geometry test. The difference in detected-box overlap varied between the two samples.](heldout_results/comparison.png)

In the [geometry experiment](DEPTH_SENSITIVITY.md), **1,077 of 1,080** boxes that lost over 1 cm of depth tolerance were viewed within 5° of the car’s length axis. With real predictions, the effect on overlap was larger for those views on drive 0014 and smaller in the 45-drive sample.

<details>
<summary><strong>View the full AP40 sweep and sampling limits</strong></summary>

![Changes in AP40 over ten pitch biases with rounded and full-precision box parameters.](heldout_results/ap_sweep.png)

| Held-out sample | Frames | AP40 at exact pitch | Change at −1° | Change at +1° |
|---|---:|---:|---:|---:|
| Drive 0014 | 235 | 1.636 | 0.000 | −0.025 |
| Across 45 drives | 172 | 7.150 | 0.000 | +0.076 |

Changes are in percentage points. The samples share four frames. The 95% drive bootstrap interval for the multi-drive +1° change spans −0.464 to +0.184 points. Each sample lost one fixed match at +1° in the rounded export. Both crossings disappeared at full precision.

The experiment uses a public checkpoint and a subset of KITTI. It cannot establish a physical mounting tolerance. [Full results and controls](HELDOUT_RESULTS.md)

</details>

<details>
<summary><strong>Run the experiments and regenerate the figures</strong></summary>

Start with `python3 geometry.py` for a synthetic example using NumPy and Matplotlib. The [research plan](RESEARCH_PLAN.md) defines the coordinate conventions.

- [KITTI geometry audit](KITTI_AUDIT.md#reproduce) and [depth tolerance protocol](DEPTH_SENSITIVITY.md#measurement-and-verification)
- [Training-drive pilot](DETECTOR_PILOT.md#reproduce), [manifest](detector_results/preview_51/manifest.json) and [pilot note](rotation_matters_research_note.pdf)
- [Held-out plan](HELDOUT_PLAN.md), [reproduction guide](HELDOUT_REPRODUCTION.md) and [prediction manifest](heldout_results/predictions/manifest.json)

After preparing the held-out inputs, run [`python3 readme_figures.py`](readme_figures.py) with Pycairo, Pillow and Lato installed. The opening frame shows five matched predictions at exact pitch. The animation recomputes overlap for one cached detection between the ten measured AP settings. Original images, checkpoint files and source archives are excluded.

</details>

## Sources and attribution

Based on [Moon, Bae and Im (2023)](https://arxiv.org/abs/2310.05366) and [MonoDLE by Ma et al. (2021)](https://github.com/xinzhuma/monodle).

[KITTI Object](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) and [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) are by Andreas Geiger, Philip Lenz, Christoph Stiller and Raquel Urtasun. KITTI-derived data and cropped, rotated or annotated images in this repository are distributed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
