# Held-out detector check

This is a follow-up to the [one-drive training pilot](DETECTOR_PILOT.md). I fixed the following choices before evaluating the new predictions. I had already seen the validation annotations during the geometry study. The new data are held out with respect to MonoDLE's published training split. The viewing-angle cutoff is exploratory.

## Samples

* **Drive 0014** includes all 235 validation IDs of 2011_09_26_drive_0014. I chose it for the large number of views along the length of a car in the annotation study. It contains 234 such Moderate annotations out of 507 before cropping. Treat nearby frames as correlated. No confidence interval will be inferred from this one drive.
* **Across drives** includes up to four validation frames per drive, 172 frames from all 45 drives. Shuffle each drive in sorted drive order starting from the Object ID order using NumPy RandomState(2027). Keep all selected frames, including those without eligible cars. This gives more weight to small drives than a uniform sample of all 3,769 frames. Four frames occur in both samples. Do not pool the two results or call them independent replications.
* Check the complete membership lists against the MonoDLE train and validation lists. Read the original left-color PNGs from the KITTI Object archive and verify filenames, byte counts and CRCs. This avoids transferring the full training and test archive. No video or training-drive frames enter either estimate.

## Comparisons

Run native inference first. Check matching and scoring with the released evaluator functions and verify projection of at least one native asymmetric car. A native subset AP cannot be used to confirm the published full validation score. The AP comparison uses the pilot's unchanged Moderate Car filters, score rounding, K=50, 0.2 pre-uncertainty cutoff and oriented-box IoU strictly above 0.70. Full 3D precision with unchanged 2D predictions and scores is a secondary check.

Use the same 940 × 282 valid window in level and +3° images. After the training pilot, the primary view preserves image scale by padding the visible region back to its original position. Retain the enlarged crop to check for depth-scale bias. For a fixed +3° target image, freeze the center, size, decoded yaw, scores, detections and ignore decisions. Change only the pitch used in Ry(yaw) Rx(3° + bias). The transformed annotation uses Rx(3°) Ry(source yaw). This is the interpretation of [Equation 4](https://arxiv.org/html/2310.05366v1) defined in the original plan.

The primary comparisons are the changes in AP40, in percentage points, at −1° and +1° versus exact pitch. Include the complete bias sweep of −3°, −2°, −1°, −0.5°, −0.25°, 0°, +0.25°, +0.5°, +1° and +2°. Recompute matches at each bias. For the multi-drive sample, draw whole drives with replacement 1,000 times with the same draws across biases and report percentile intervals. These are descriptive under this sampling scheme. Check the entire sweep for threshold crossings even if the AP curve is constant.

## Viewing angle and localization

Keep one-to-one pairs based on descending 2D IoU of at least 0.50. Define aspect using the transformed annotation's geometric center in color-camera coordinates and its length axis in the car's horizontal plane. Compare the under-5° and remaining groups by eligible and matched counts, median signed and absolute within-pair IoU changes, and gains and losses at 0.70. Include zero-overlap pairs. The geometry study defined a change in allowable depth error, whereas these pairs measure changes in overlap at the detector's actual errors. These quantities can behave differently. Replace the predicted center with the label center in a diagnostic while preserving size and yaw. Never report this oracle test as detection accuracy.

For an illustrative detection prefer the primary +1° crossing closest to 0.70 at exact pitch. If none, use the nearest pair at exact pitch. Report any changes with unrounded geometry. Do not tune the cutoff, viewing-angle groups, images or biases after seeing predictions.
