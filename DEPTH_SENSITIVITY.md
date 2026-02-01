# When does pitch bias change a 3D overlap decision?

[Two-page research note](rotation_matters_research_note.pdf) · [Trained MonoDLE pilot](DETECTOR_PILOT.md)

## Controlled experiment

For each of 7,874 KITTI Moderate car annotations, I measured the optical depth error at which the oriented 3D intersection-over-union (IoU) first reaches 0.70. With a fixed +3° camera rotation, Equation 4, the source annotation’s yaw and the correct dimensions, a +1° pitch bias reduced the median paired depth allowance by **2.75 mm**. The 5th–95th percentiles of the loss were 1.23–17.25 mm. Each observation is an annotation. The same car may occur in several frames. [Geometry audit](KITTI_AUDIT.md) · [Rotation Matters, Eq. 4](https://arxiv.org/html/2310.05366v1)

| Pitch supplied | Bias | Median depth allowance | Median paired change from exact pitch |
|---|---|---|---|
| 0° | −3° | 38.92 cm | +3.50 mm |
| 2° | −1° | 38.79 cm | +1.94 mm |
| 3° | 0° | 38.61 cm | 0.00 mm |
| 4° | +1° | 38.24 cm | −2.75 mm |

Each paired change is computed within a car before taking the median. As an example, imposing the same 40 cm optical depth error on every box put 3,590 above threshold at exact pitch and 3,518 above threshold with +1° bias. These counts describe sensitivity to a chosen error. The distribution of depth errors made by a detector must be measured separately. [All 17 imposed errors](depth_results/threshold_counts.csv)

## Viewing angle

The larger reductions clustered where the camera sees the front or rear of a car. Define the aspect angle as the acute horizontal angle between the viewing ray and the car’s length axis. An angle near 0° is a view along the car. An angle near 90° is a broadside view. I chose a 5° split after inspecting the angle distribution, so this is an exploratory comparison.

| Aspect | Annotations | Median allowance at exact pitch | Median loss at +1° | Loss over 1 cm |
|---|---:|---:|---:|---:|
| Under 5° | 1,454 | 52.21 cm | 1.52 cm | 1,077 (74.1%) |
| 5° and above | 6,420 | 35.66 cm | 0.25 cm | 3 (0.05%) |

The near-aligned group starts with a larger depth allowance. Its median paired loss relative to that allowance was 3.10%, compared with 0.67% in the other group. The direction of the absolute difference held in all 15 drives with at least 10 observations per group. Those drives also contributed to the exploratory split. A prospective check could fix this grouping before measuring detected boxes.

The concentration depends on rotation order. In a control using camera-frame rotation, the median losses for the two groups were 1.08 and 0.56 cm, respectively. With that construction 888 near-aligned and 1,065 other annotations lost more than 1 cm. The large difference in counts between constructions makes the paper’s coordinate convention a concrete question for the authors. [Figure](depth_results/depth_tolerance.pdf) · [Full measurements](depth_results/depth_limits.csv)

## Measurement and verification

Use rectified left-color coordinates with x right, y down and z forward. For the source KITTI bottom-center label, subtract half the height from y and add the translation from the full P2 matrix. Apply Q = Rx(3°) to get the true target center C. Reference corners use Q Ry(ψ), where ψ is source yaw. The main estimate uses Ry(ψ) Rx(3° + δ). The control uses Rx(3° + δ) Ry(ψ).

For an imposed depth error d, place the estimated center at C + d C / Cᶻ. This keeps the center pixel fixed and changes camera z by exactly d. The resulting Euclidean translation can be larger than d. Holding both orientations fixed, the intersection of two centered, centrally symmetric cuboids is maximal at zero offset and decreases along either direction of the same ray. I bisected the 0.70 crossing over 27 iterations for every box and verified both signs. Each search interval ended under 0.00005 mm wide. This is numerical precision only. KITTI labels have finite precision.

The overlap routine clips each face against the six planes of the other cuboid and sums signed pyramid volumes. Independent intersection by plane triples agreed within 10⁻¹² on 100 randomly posed pairs with unequal dimensions and displaced centers. When evaluated at 120 saved depth limits (40 randomly selected cars × three biases, seed 2027), the independent IoU was within 0.00000006 of 0.70.

To regenerate, keep the two original KITTI annotation ZIPs in Downloads or pass their directory with `--data` to the first command. The [original audit](KITTI_AUDIT.md) records the validation index and hashes.

```sh
python3 depth_margin.py
python3 depth_figure.py
```

## Detector protocol

The detector runner reads the official [MonoDLE source ZIP](https://github.com/xinzhuma/monodle/archive/e426aa65fdc7ceedcaab0d637acf3d3425d0736c.zip) as `monodle-main.zip` in Downloads, or accepts its location with `--source`. Revision e426aa65fdc7ceedcaab0d637acf3d3425d0736c has the same ordered validation IDs as the audit. The model needs the [official trained weights](https://drive.google.com/file/d/1jaGdvu_XFn5woX0eJ5I2R6wIcBLVMJV6/view?usp=sharing). PyTorch loads the complete model state with strict parameter matching. The adapter skips the redundant ImageNet initialization. Input dimensions, image normalization, 50 heatmap candidates, the pre-uncertainty cutoff of 0.2, output rounding and the decoder follow the release. [MonoDLE](https://github.com/xinzhuma/monodle)

- **Pilot.** The local left-color preview has 51 frames mapped to Object IDs from one training drive. It is compressed and carries a frame counter. Report pilot results separately from held-out performance.
- **Validation.** Use the 3,769 held-out frame IDs and the [KITTI Object left-image ZIP](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d). Compare the native result to MonoDLE’s published release before interpreting the tilted views. The paper trained on a different crop.
- **Views.** Native keeps the full image. The crop-only and +3° views share a 940 × 282 centered field, chosen for valid image support and the network aspect ratio. Use a warped image and updated principal point. Rotate true centers around the left color optical center. Retain the original Moderate eligibility filters and ignore newly truncated or too-small labels in either view. Match against the same eligible cohort in the two cropped views. The native cohort is larger.
- **Scoring.** Cache decoded predictions once per view. Vary only supplied pitch for the tilted images. Evaluate Car-only predictions with oriented IoU strictly above 0.70. As in MonoDLE’s 3D evaluation, vans and difficult cars can absorb matches, short detections are ignored and 2D DontCare suppression is confined to the 2D metric. Rematch at each bias. Diagnostic pairs use descending 2D IoU of at least 0.50 with unique assignments, fixed across biases. For full validation the script uses 1,000 paired drive resamples with seed 2027 and recomputes score thresholds for each resample.
- **Checks.** On controlled predictions over all 3,769 frames, the AP calculation agreed with the upstream threshold selection, matching and AP40 functions given the same overlap matrix. Feeding eligible upright labels back as predictions yielded 100 AP40. A model with temporary test parameters exercised image preprocessing, forward passes, decoding, caching and all three views. These are software checks. The [pilot report](DETECTOR_PILOT.md) covers the later run with the trained checkpoint.

### Additional pilot controls

Before loading the trained checkpoint, I added a check for image scale. Resizing a 940-pixel crop to a fixed network width magnifies an object by about 1.32× compared with the 1,242-pixel preview. A model relying on apparent height could infer a shallower depth. For both the level and tilted views, a second condition puts the identical visible pixels back on a black canvas of the original size at the original crop offset. This preserves the native scale and principal point. Black borders introduce their own distribution shift. Compare signed depth errors on the same annotations paired in every view, and report how many qualify. The original crop remains the primary analysis.

As a diagnostic on fixed 2D matches, replace just the predicted geometric center with the transformed label center. Keep the learned size and yaw, and repeat the supplied-pitch sweep. Count how many overlaps now exceed 0.70 and how many change sides relative to exact pitch. The diagnostic uses privileged ground truth, excludes unpaired cars and cannot supply an AP estimate. Occasional repeated views of a single vehicle can drive a large fraction of a one-drive result.

For independent numerical checks, run `python3 verify_study.py` with the annotation, calibration and MonoDLE source ZIPs in Downloads. It uses the saved depth limits, a separate cuboid intersection routine, and four scoring functions from the pinned MonoDLE source. It checks AP on synthetic predictions given identical overlaps and verifies the perfect prediction case.
