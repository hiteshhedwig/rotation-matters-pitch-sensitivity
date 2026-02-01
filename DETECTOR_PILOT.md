# Camera pitch calibration and MonoDLE predictions

[Two-page research note](rotation_matters_research_note.pdf) · [Geometry audit](KITTI_AUDIT.md) · [Depth experiment and scoring protocol](DEPTH_SENSITIVITY.md) · [Run manifest](detector_results/preview_51/manifest.json)

The follow-up on 403 unique validation images is described in [Held-out results](HELDOUT_RESULTS.md).

## Main result

At a fixed +3° simulated camera tilt, a +1° bias in the pitch supplied to Equation 4 changed oriented 3D IoU by a median of **−0.00065** among 130 matched predictions at native image scale. No pair crossed 0.70. Moderate Car 3D AP40 was **5.03 at every tested bias**. Changing the input image from level to tilted at the same scale had a much larger effect, from 41.54 to 5.03 AP40. The latter contrast includes all the network’s responses to a different image and cannot be attributed to calibration error.

This is a pilot on 51 compressed frames of **one training drive**. The 130 pairs include repeated sightings. The viewing angles span 12.38° to 32.68° from the vehicle’s long axis. The clip therefore misses the under-5° views that stood out in the [controlled study](DEPTH_SENSITIVITY.md). A flat pilot curve gives no basis for specifying a real camera mounting tolerance. No confidence interval is reported for a single drive.

## Where the score went

| Image condition | Eligible annotations | Car predictions | Fixed 2D pairs | Signed depth error | Median 3D IoU | AP40 |
|---|---:|---:|---:|---:|---:|---:|
| [Original](detector_results/preview_51/native.json) | 163 | 217 | 160 | +0.04 m | 0.7520 | 45.78 |
| [Level, enlarged](detector_results/preview_51/crop.json) | 133 | 203 | 130 | −6.19 m | 0.0000 | 0.00 |
| [Tilted, enlarged](detector_results/preview_51/pitch.json) | 133 | 184 | 127 | −5.85 m | 0.0000 | 0.00 |
| [Level, native scale](detector_results/preview_51/crop_pad.json) | 133 | 200 | 130 | +0.11 m | 0.7618 | 41.54 |
| [Tilted, native scale](detector_results/preview_51/pitch_pad.json) | 133 | 183 | 130 | +0.54 m | 0.5404 | 5.03 |

Tilted rows use the correct pitch. Depth is median predicted minus labeled camera z over the **127 annotations paired in all five views**. IoU uses all fixed pairs in that row. AP40 independently rematches all detections against the full frame labels for each pitch. Eligibility is shared across the four cropped views. The original frame retains a larger field, so the difference between its AP and the cropped AP also reflects a cohort change.

The primary enlarged crop gave zero AP even at level pitch. To check the effect of scale, I placed the same 940 × 282 pixel region at its original location on a black 1,242 × 374 canvas. Both images then pass through MonoDLE’s standard 1,280 × 384 transform. This restores the original effective focal length in the network input and changes the boundary context. It leaves 3D camera coordinates unchanged. At level pitch the median predicted-to-labeled depth ratio rose from 0.776 to 1.003 over the 127 common matches. The signed error pattern is consistent with sensitivity to apparent object size. Padding is a secondary control with a distribution shift of its own.

![Matched depth and overlap changes](detector_results/preview_51/pilot_effects.png)

## What changing the supplied pitch did

Using the native-scale tilted image, I froze all predictions and evaluated the same boxes at ten signed biases. The supplied orientation is Ry(predicted yaw) Rx(3° + bias), with object length along local x. Only local corner orientation changes. The physical target rotation uses Rx(3°) Ry(label yaw). The use of these axes is an interpretation of [Equation 4](https://arxiv.org/html/2310.05366v1). The paper’s original crop-trained checkpoint and evaluation code were unavailable.

| Bias | Median paired IoU change | Largest absolute change | Fixed pairs above 0.70 | AP40 change |
|---|---:|---:|---:|---:|
| −3° (disabled) | +0.00096 | 0.00869 | 30 / 130 | 0.00 pp |
| −1° | +0.00047 | 0.00436 | 30 / 130 | 0.00 pp |
| 0° | 0 | 0 | 30 / 130 | 0.00 pp |
| +1° | −0.00065 | 0.00608 | 30 / 130 | 0.00 pp |
| +2° | −0.00142 | 0.01330 | 30 / 130 | 0.00 pp |

The full sweep recorded zero gains and zero losses at the threshold, including for the uncompensated case. At exact pitch 53 pairs were below 0.50. Replacing only the geometric center with the transformed label center raised median IoU from 0.5404 to 0.8497 and the count above 0.70 from 30 to 130. This diagnostic uses ground truth, including lateral and vertical position. It cannot isolate depth alone or provide deployable performance.

I selected the pair closest to 0.70 at exact pitch. Its IoU reached 0.700032 at +2°. A post hoc check retained full precision for dimensions, position and yaw while keeping the official rounded 2D boxes and scores. That case then reached 0.702924. Tilted AP and all 130 threshold decisions were unchanged across the sweep. Level padded AP changed from 41.54 to 41.83. [Precision check](detector_results/preview_51/unrounded_3d.json)

![Nearest pair and precision check](detector_results/preview_51/nearest_pair.png)

## What the pilot can support

The 51 Object IDs correspond to the left-color preview of 2011_09_26_drive_0001. Its compression, frame counter and one-row height difference from the original PNGs can affect inference. These IDs are outside MonoDLE’s 3,769-frame validation list. The public [MonoDLE release](https://github.com/xinzhuma/monodle) reports native Moderate AP40 of 13.72 on that validation list. The pilot’s native AP cannot verify that number. This experiment uses a pure rotation homography, a different crop and an independent full-orientation evaluator. It is an extension motivated by the paper.

**Proposed held-out analysis after this pilot.** Verify native AP first, retain the enlarged crop as a documented failure mode, and report the native-scale padded view as the main sensitivity comparison for the public checkpoint. Record that the choice follows this pilot. Keep the ±1° contrasts, signed sweep, matched visibility rules and drive bootstrap fixed. Compare the under-5° group against other views with pairing coverage and per-pair IoU changes. This subgroup arose from the validation annotations, so confirmation on new drives would be stronger. The [KITTI Object left-color archive](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) is about 12 GB and can remain zipped.

A useful question for Prof. Im is how the original implementation defines local length and composes yaw with camera rotation, and how the crop-trained models handle the change of effective focal length. Both choices affect the interpretation of a pitch sensitivity curve.

## Reproduce

The [manifest](detector_results/preview_51/manifest.json) records input and code SHA-256 hashes, software versions and GPU. Use the original MonoDLE ZIP, epoch 140 checkpoint, KITTI calibration and label ZIPs and the exact preview in Downloads. The [protocol](DEPTH_SENSITIVITY.md) links the public inputs. The preview is a local derivative. All predictions are cached so the diagnostics can be recomputed without the video, checkpoint or GPU. Figure generation needs the video for the example overlay.

```sh
# Inference used Python 3.12, PyTorch 2.10 and OpenCV 4.13.
OPENBLAS_NUM_THREADS=1 python3 -B detector_study.py \
  --checkpoint ~/Downloads/checkpoint_epoch_140.pth \
  --preview ~/Downloads/phase1a_kitti_rgb_preview.mp4

# Analysis used system Python with NumPy, Matplotlib, OpenCV, ReportLab and Lato fonts.
python3 detector_diagnostics.py
python3 pilot_figure.py
python3 research_note.py
python3 verify_study.py --preview ~/Downloads/phase1a_kitti_rgb_preview.mp4 \
  --pilot-results detector_results/preview_51
```

For a fresh prediction run add `--output /tmp/monodle-repeat`. Omitting `--preview` switches to the full Object image ZIP. Use `--views native` first to check the baseline, then `--views crop pitch crop_pad pitch_pad` for the matched conditions. The validation run stores results separately in `detector_results/val_3769`. Pass that path to `detector_diagnostics.py --run`. The figures and two-page note are specific to the pilot.

I repeated inference and reproduced the rounded predictions and all five summaries. Using the same IoU matrices and ignore masks, MonoDLE’s reference matching and scoring routines agreed on all 23 view/angle settings. For 160 native pairs and 130 tilted padded pairs at each of four angles, independent plane-triple intersection agreed with face clipping within 4 × 10⁻¹⁵ IoU. The checks validate numerical consistency only.

[Per-pair CSV](detector_results/preview_51/matched_boxes.csv) uses zero-based indices into the Car/Van rows and cached Car predictions in each frame. [Diagnostics](detector_results/preview_51/diagnostics.json) contains all pitch settings, percentiles and label-center controls.
