# Camera pitch and 3D box geometry on KITTI

This audit tests the pitch term in Equation 4 of Moon, Bae and Im's *Rotation Matters*. It uses real annotated dimensions and headings with a synthetic +3° change of camera coordinates. It assumes perfect target centers and sizes. The yaw inputs are controlled diagnostics. Measuring detection AP requires predicted boxes, scores, image-level filtering and matching. [Paper, Sections 3 and 4](https://arxiv.org/html/2310.05366v1)

## What the audit measured

The 3,769 validation frames cover 45 drives and contain 14,385 Car annotations. The primary cohort comprises 7,874 annotations across 3,147 images. It uses MonoDLE's Moderate ground-truth filter on the original labels, with 2D height strictly greater than 25 pixels, occlusion at most 1, and truncation at most 0.30. The same annotation can represent a car seen in several frames. The unit of analysis is one annotated box. All percentiles describe the observed annotations and weight each box equally. [MonoDLE filter](https://github.com/xinzhuma/monodle/blob/main/lib/datasets/kitti/kitti_eval_python/eval.py) · [KITTI protocol](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)

| Supplied pitch | Bias | Motion vs exact-pitch output | IoU vs exact-pitch output | Error vs physical box | IoU vs physical box |
|---|---|---|---|---|---|
| 0° | −3° | 5.80 cm | 0.9513 | 10.62 cm | 0.9288 |
| 2° | −1° | 1.93 cm | 0.9829 | 11.06 cm | 0.9144 |
| 3° | 0° | 0.00 cm | 1.0000 | 11.72 cm | 0.9060 |
| 4° | +1° | 1.93 cm | 0.9829 | 12.58 cm | 0.8969 |

Table entries are medians for Equation 4 with the KITTI source yaw. Distances average the eight corresponding corner displacements per car before taking the median. At ±1°, the 5th–95th percentile interval for motion from the exact-pitch output was 1.80–2.16 cm. Its symmetry follows from the displacement formula 2r sin(|δ|/2), where r is the radius of a corner about the pitch axis. For local length along x, r = √(height² + width²)/2. Moving a car farther away leaves this 3D distance unchanged.

At exact pitch, 7,190 of 7,874 boxes (91.3%) had over 10 cm of error relative to physical truth. Absolute source yaw was between 60° and 120° for 6,723 boxes. For that heading range the median was 11.83 cm, compared with 0.80 cm below 30°. With the controlled source yaw, physical IoU was lower at exact pitch than with pitch disabled in 7,367 boxes. This observation concerns the chosen rotation axes and yaw definition. The original detector predicts yaw in the target view.

The smallest physical IoU over the ten biases for the main construction was 0.8723. All boxes cleared the 0.70 car threshold with the other parameters held ideal. The next empirical question is how often pitch bias pushes real detections across that threshold when depth, center, dimensions and yaw already have errors. The audit cannot establish a mounting tolerance or attribute a change in AP to heading compensation alone.

## Coordinate and numerical checks

- Rectified camera axes point right, down and forward. Matrices act on column vectors. A positive +3° coordinate rotation about x moves the optical-axis ray up by fᵧ tan(3°) pixels. Local box dimensions follow MonoDLE's x, y, z convention of length, height, width. The location in the label is the bottom center. The geometric center is half a height above it. [MonoDLE corner construction](https://github.com/xinzhuma/monodle/blob/main/lib/datasets/kitti/kitti_utils.py)
- For P2 = K [I | t], recover t from the full last column. A reference-frame point X maps to Q(X + t) in the tilted color-camera frame, with Q = Rx(3°). The independent image warp uses K Q K⁻¹. All eight corners were in front of both cameras for 14,316 cars, including every Moderate car. The largest coordinate disagreement was 1.17 × 10⁻¹⁰ pixels or less. The other 69 cars still contribute to the 3D analysis. The validation uses the original image coordinates with no crop or network resize.
- For 5,475 fully visible, untruncated, projectable cars, the median 2D IoU between the envelope of projected corners and the actual KITTI rectangle was 0.9754. The homography test establishes internal consistency. Only the annotation comparison and visual overlays check agreement with external observations.
- The physical target basis is Rx(3°) Ry(ψ). The main estimate is Ry(ψ) Rx(3° + δ). In the first expression the camera rotation acts on the yawed object. In the second expression pitch acts first in the object's local frame. The two operations generally do not commute. The study follows the printed multiplication order using KITTI corners, since the paper's vector of dimensions uses different notation. It makes no assumption about the authors' unpublished implementation.
- A control substitutes the azimuth of the target length axis, computed as atan2(−z, x), into Equation 4. The median error at true pitch remains 11.72 cm. Applying pitch in the camera frame with the source yaw gives zero error at true pitch by construction.
- An exploratory check uses B = Ry(90°) and evaluates Ry(ψ) B Rx(3° + δ) Bᵀ. This expresses the same upright box with its length along local z and applies pitch around the new local x axis. At zero supplied pitch the corners agree with the original upright box. The altered physical axis gives 3.63 cm median incremental motion at +1°, compared with 1.93 cm in the primary construction. This tests the sensitivity to an implementation choice. It does not identify the convention used in the authors' code.
- The main IoU routine clips the faces of concentric equal-size boxes against each other. A separate implementation enumerates intersections of plane triples. On 100 validation comparisons (20 sampled annotations × 5 angle settings, seed 2027) the maximum absolute difference was below 5 × 10⁻¹³. The centered routine assumes a shared center and identical dimensions. The subsequent [detector study](DETECTOR_PILOT.md) uses a separate general routine for displaced boxes of unequal dimensions.

## Reproduce

Use the two original [KITTI Object](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) ZIPs, named `data_object_label_2.zip` and `data_object_calib.zip`. The scripts read them directly. The tested environment used Python 3.8.10, NumPy 1.17.4 and Matplotlib 3.1.2. The optional video check used OpenCV 5.0.0. Run from the project folder. Pass `--data /path/to/archives` to either command to override the default Downloads folder.

```sh
python3 kitti_audit.py
python3 audit_figures.py
```

To regenerate the image figure from the local 108-frame left-color preview of the raw drive, use the following command. The video has a one-row height difference from the source images and contains a frame counter. It serves as a visual check. The script takes the tallest valid, untruncated car at each of frames 6, 21 and 67. Frame selection favors clear examples. Each panel uses the same display crop, applied after projection. Their Object IDs are 003760, 000045 and 002016, all outside validation. [KITTI raw sequences](https://www.cvlibs.net/datasets/kitti/raw_data.php)

```sh
python3 audit_figures.py --preview ~/Downloads/phase1a_kitti_rgb_preview.mp4
```

The included [frame index](kitti_frames.csv) combines the 3,769 [MonoDLE validation IDs](https://github.com/xinzhuma/monodle/blob/main/data/KITTI/ImageSets/val.txt) with 51 training frames of raw drive 2011_09_26_drive_0001. The validation IDs were checked against [OpenPCDet](https://github.com/open-mmlab/OpenPCDet/blob/master/data/kitti/ImageSets/val.txt). For each zero-based Object ID i, use the line numbered train_rand[i] in train_mapping, counting lines from 1. The drive and raw frame fields come from that line. Only validation rows contribute to the sweep. [KITTI devkit mapping rules](https://github.com/bostondiditeam/kitti/blob/master/resources/devkit_object/readme.txt) · [Permutation and mapping](https://github.com/bostondiditeam/kitti/tree/master/resources/devkit_object/mapping)

- [Audit metadata](kitti_results/audit.json) records file hashes, checks, cohort counts and metric definitions. Preview SHA-256 is `1f043bf07fbdde1451a6f82bdfe412d52e073f54a6be1fd22da64cd2a3e93d9a`.
- [Summary](kitti_results/summary.csv) gives the full signed sweep by cohort and absolute yaw interval. Bins include the lower limit and exclude the upper limit.
- [Per-car table](kitti_results/cars.csv) uses the six-digit Object frame ID and one-based label line as a key. Each row corresponds to the same row in [the full arrays](kitti_results/sweep.npz). The array `values` has axes annotation, construction, signed pitch bias, metric. Axis labels are in `modes`, `biases` and `metrics`. The Boolean `moderate` array selects the primary cohort.
