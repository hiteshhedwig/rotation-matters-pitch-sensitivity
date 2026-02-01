# Reproduce the two held-out samples

The [analysis plan](HELDOUT_PLAN.md) records the choices made before evaluating these detector predictions. The [45-drive selection](heldout_results/spread_frames.csv) and [drive 0014 selection](heldout_results/drive14_frames.csv) are fixed. They share four Object IDs. Keep their summaries separate.

## Data and environment

Use the [KITTI Object](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) calibration and label ZIPs, [MonoDLE source](https://github.com/xinzhuma/monodle) at revision e426aa65fdc7ceedcaab0d637acf3d3425d0736c, and the [released checkpoint](https://drive.google.com/file/d/1jaGdvu_XFn5woX0eJ5I2R6wIcBLVMJV6/view?usp=sharing). Use the original names in Downloads. The [prediction manifest](heldout_results/predictions/manifest.json) lists SHA-256 hashes, Python package versions and GPU. Inference used the same Python 3.12 environment as the pilot. The scripts also work with a custom data directory via `--data` where indicated. Analysis uses NumPy, OpenCV and Matplotlib. The PDF generator uses ReportLab and Lato fonts.

The two samples require 403 distinct unmodified PNGs totaling 331,975,707 bytes. The range procedure downloads only those members of the 12,569,945,557-byte archive, plus its directory and per-member headers. Run in the project directory. The repository includes [annotated figures and derived results](README.md#sources-and-attribution). Original KITTI input files and model weights must be obtained separately.

```sh
mkdir -p validation_data/frames
curl -sS --fail --retry 3 -r 12568379881-12569945556 \
  https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip \
  -o validation_data/directory.bin
for group in spread drive14
do
  python3 validation_images.py "$group"
  if grep -q '^url' "validation_data/$group.curl"
  then
    curl -sS --parallel --parallel-max 4 --config "validation_data/$group.curl"
  fi
  python3 validation_images.py "$group"
done
```

The final check should show zero pending for both samples. Repeat the loop after interrupted downloads. Each generated request pins the original archive ETag. The reader checks the member header, filename, sizes, CRC32 and PNG signature. With an existing complete `data_object_image_2.zip` in Downloads, only the directory request is needed. This file is used to verify the archive release. The cached predictions suffice to rescore without downloading any image data.

## Inference and verification

```sh
# Use a Python environment with PyTorch and the versions in the prediction manifest.
python3 heldout.py --views native
python3 heldout.py --views crop_pad pitch_pad crop pitch
# Rebuild diagnostics, verify AP and compare independent 3D intersection algorithms.
python3 heldout_analysis.py spread drive14
python3 ap_trace.py spread drive14
python3 heldout_figure.py
python3 validation_note.py
```

The native, level and tilted conditions share the [pilot implementation](detector_study.py). The sample selection and ZIP reader are separate. The predictor checks the pinned pilot input and program hashes before inference. Predictions are cached by Object ID and view, so a frame appearing in both samples is inferred only once per view. The saved cache includes decoded and two-decimal values. The original detector format rounds each exported field to two decimals. The precision check keeps 2D boxes and scores rounded and restores dimensions, centers and yaw to decoded precision. The two-dimensional assignments must match exactly.

For cached evaluation run `python3 heldout.py --score-only` followed by `python3 heldout_analysis.py spread drive14`. Rescoring needs the original annotation and calibration ZIPs, the MonoDLE source ZIP for the split and scoring checks, and the KITTI directory index. The directory index is only 1.57 MB. The [AP trace](ap_trace.py) replays the raw and rounded matches at the exact-pitch cutoffs and at each bias’s own cutoffs. This diagnostic was added after inspecting the multi-drive result. The [controlled depth limits](depth_results/depth_limits.csv) join to the eligible boxes by Object ID and one-based label line. The script independently recomputes the aspect angle and rejects disagreement greater than 10⁻⁹ degrees. The overlay needs original images. To repeat inference from scratch use a fresh working copy without the prediction subdirectories, preserving the original for comparison.

## Output keys

- Each sample directory has a manifest with its precise Object IDs and image CRCs. The matching cache stores Car predictions. The Car/Van row index and prediction index in diagnostic tables are zero-based.
- `native.json`, `crop_pad.json`, `pitch_pad.json`, `crop.json` and `pitch.json` contain target counts and AP. For tilted views subtract 3° from supplied pitch to get the bias. Changes are in AP percentage points. The padded tilted condition is primary.
- `eligible.csv` records eligible cars, viewing angle, pair availability and geometric depth allowance lost. `matched_boxes.csv` includes every fixed 2D pair with both center conditions and both export precisions. Rows repeat across settings.
- `aspect_summary.csv` includes all eligible and paired counts by angle, center treatment, precision and bias. The geometric loss on those same pairs uses the imposed-depth experiment and annotated geometry. The IoU changes use the detector's predicted geometry.
- `transitions.json` records every fixed-pair threshold crossing seen at either precision, with both IoUs. It can contain multiple entries per pair. `case.json` gives the prespecified example. `checks.json` records the number of independent intersections and upstream AP comparisons.
- `drive14` has one drive, so it has no drive-level interval. The `spread` interval resamples 45 drives with replacement, reuses the same draws across angles, and recomputes recall thresholds and AP. A zero-width interval from unchanged classifications is not an equivalence test.
