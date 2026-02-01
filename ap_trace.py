"""Explain AP changes by separating accepted matches and the sampled score cutoffs."""
import argparse
import json
import numpy as np

from detection_eval import box_pairs, drive_counts, fixed_pairs, overlaps
from heldout import INPUT, OUT, PRED, PITCH, BIASES, SOURCE, frames_from_cache, selections, write_json
from verify_study import reference_functions


def trace(data, group):
    reference = reference_functions(data / SOURCE)
    root = OUT / group
    rows = selections(group)
    output = {}
    for raw in (False, True):
        if raw:
            report = json.loads((root / "unrounded_3d.json").read_text())["pitch_pad"]
        else:
            report = json.loads((root / "pitch_pad.json").read_text())
        frames = frames_from_cache(data, PRED / "pitch_pad", rows, "pitch_pad", unrounded_3d=raw)
        pairs = box_pairs(frames)
        bounds = pairs[-1]
        selected = set(fixed_pairs(frames, pairs))
        scores = np.unique(np.concatenate([f.pred[:, -1] for f in frames]))[::-1]
        def counts_at(bias):
            iou = overlaps(pairs, PITCH + bias)
            totals, counts = drive_counts(frames, bounds, iou)
            n, table = int(totals.sum()), counts.sum(axis=0)
            hit, tp, fp = table.T
            hits = np.repeat(scores, np.diff(np.r_[0,hit]))
            limits = reference.get_thresholds(hits, n)
            cut = np.asarray([np.flatnonzero(scores == value)[0] for value in limits], int)
            return iou, tp, fp, cut
        def sampled(tp, fp, cut):
            p = tp[cut] / np.maximum(1, tp[cut] + fp[cut])
            envelope = np.maximum.accumulate(p[::-1])[::-1]
            return float(100*envelope[1:].sum()/40), envelope
        baseline, tp0, fp0, cut0 = counts_at(0)
        ap0, _ = sampled(tp0, fp0, cut0)
        sweep = {}
        for bias, result in zip(BIASES, report["conditions"]):
            iou, tp, fp, cut = counts_at(bias)
            ap, precision = sampled(tp, fp, cut)
            np.testing.assert_allclose(ap, result["ap40"], atol=1e-10, rtol=0)
            fixed, _ = sampled(tp, fp, cut0)
            crossings = []
            for k in np.flatnonzero((baseline > .7) != (iou > .7)):
                image = int(np.searchsorted(bounds, k, side="right") - 1)
                frame = frames[image]
                g, d = divmod(int(k - bounds[image]), len(frame.pred))
                crossings.append(dict(object_id=frame.name, car_van_index=g, prediction_index=d,
                                      ignored_label=bool(frame.ignored[g]), paired=bool(k in selected),
                                      score=frame.pred[d,-1], before=baseline[k], after=iou[k]))
            sweep[bias] = dict(ap40=ap, delta_pp=ap-ap0, tp_all=int(tp[-1]), fp_all=int(fp[-1]),
                               min_tp_difference=int((tp-tp0).min()), max_tp_difference=int((tp-tp0).max()),
                               min_fp_difference=int((fp-fp0).min()), max_fp_difference=int((fp-fp0).max()),
                               delta_at_exact_cutoffs_pp=fixed-ap0, resampling_cutoffs_pp=ap-fixed,
                               score_cutoffs=scores[cut].tolist(), interpolated_precision=precision.tolist(),
                               crossings=crossings)
        output["unrounded" if raw else "export"] = sweep
        print(group, raw, "exact", sweep[0]["tp_all"], sweep[0]["fp_all"], "plus1", sweep[1])
    write_json(root / "ap_trace.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=["spread","drive14","full"])
    args = parser.parse_args()
    for group in args.groups:
        trace(INPUT, group)
