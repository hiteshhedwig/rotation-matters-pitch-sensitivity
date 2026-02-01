"""Moderate Car AP40 with full oriented 3D overlap and paired drive resampling."""
from dataclasses import dataclass

import numpy as np

from centered_iou import oriented_iou
from geometry import rotation
from kitti_audit import car_geometry


@dataclass
class Frame:
    name: str
    drive: str
    gt: np.ndarray       # numeric KITTI columns excluding type
    ignored: np.ndarray  # difficult cars, vans, or cropped objects
    pred: np.ndarray     # numeric KITTI columns including final score
    pose: np.ndarray     # source to target coordinate rotation


def box_pairs(frames):
    """Keep every within-frame pair in label order, including ignored objects."""
    counts = [len(f.gt) * len(f.pred) for f in frames]
    boundaries = np.cumsum([0] + counts)
    gt = np.concatenate([np.repeat(f.gt, len(f.pred), axis=0) for f in frames])
    pred = np.concatenate([np.tile(f.pred, (len(f.gt), 1)) for f in frames])
    pose = np.repeat(np.stack([f.pose for f in frames]), counts, axis=0)
    return gt, pred, pose, boundaries


def overlaps(pairs, supplied):
    """Apply the supplied pitch only to local prediction corners."""
    gt, pred, pose, _ = pairs
    ha, ca, ba = car_geometry(gt)
    hb, cb, bb = car_geometry(pred)
    delta = cb - ca
    possible = np.linalg.norm(delta, axis=1) <= np.linalg.norm(ha, axis=1) + np.linalg.norm(hb, axis=1)
    possible &= (hb > 0).all(axis=1)
    iou = np.zeros(len(gt))
    if possible.any():
        gt_basis = pose[possible] @ ba[possible]
        det_basis = bb[possible] @ rotation("x", supplied)
        iou[possible] = oriented_iou(ha[possible], gt_basis, hb[possible], det_basis, delta[possible])
    return iou


def fixed_pairs(frames, pairs):
    """Greedy one-to-one matches by descending 2D IoU, at least 0.50, independent of pitch."""
    gt, pred, _, boundaries = pairs
    a, b = gt[:, 3:7], pred[:, 3:7]
    shared = np.maximum(0, np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])).prod(axis=1)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1) + (b[:, 2:] - b[:, :2]).prod(axis=1) - shared
    iou = shared / np.maximum(union, 1e-12)
    selected = []
    for frame, start, end in zip(frames, boundaries, boundaries[1:]):
        seen_gt, seen_pred = set(), set()
        for k in np.argsort(-iou[start:end], kind="stable"):
            if iou[start + k] < .50:
                break
            i, j = divmod(k, len(frame.pred))
            if frame.ignored[i] or abs(frame.pred[j, 6] - frame.pred[j, 4]) < 25:
                continue
            if i not in seen_gt and j not in seen_pred:
                seen_gt.add(i)
                seen_pred.add(j)
                selected.append(start + k)
    return np.array(selected, dtype=int)


def match_frame(eligible, ignored, scores, small, iou, cutoff=None):
    """First pass chooses scores. Precision pass prefers valid boxes by overlap."""
    used = set()
    hit_scores = []
    for i, options in enumerate(eligible):
        available = [j for j in options if j not in used and (cutoff is None or scores[j] >= cutoff)]
        if not available:
            continue
        if cutoff is None:
            chosen = max(available, key=lambda j: scores[j])
        else:
            valid = [j for j in available if not small[j]]
            chosen = max(valid, key=lambda j: iou[i, j]) if valid else available[0]
        used.add(chosen)
        if not ignored[i] and not small[chosen]:
            hit_scores.append(scores[chosen])
    if cutoff is None:
        return hit_scores
    fp = sum(j not in used and not small[j] and score >= cutoff for j, score in enumerate(scores))
    return len(hit_scores), fp


def drive_counts(frames, boundaries, overlaps_flat):
    """Tabulate changes at each score so resampling can reuse image-local matches."""
    drives = sorted({f.drive for f in frames})
    drive_id = {name: i for i, name in enumerate(drives)}
    scores = np.unique(np.concatenate([f.pred[:, -1] for f in frames]))[::-1]
    bins = {score: i for i, score in enumerate(scores)}
    changes = np.zeros((len(drives), len(scores), 3), dtype=np.int64)
    totals = np.zeros(len(drives), dtype=np.int64)
    for f, start, end in zip(frames, boundaries, boundaries[1:]):
        d = drive_id[f.drive]
        totals[d] += (~f.ignored).sum()
        local = overlaps_flat[start:end].reshape(len(f.gt), len(f.pred))
        candidates = [np.flatnonzero(row > .70) for row in local]
        small = abs(f.pred[:, 6] - f.pred[:, 4]) < 25
        args = candidates, f.ignored, f.pred[:, -1], small, local
        for score in match_frame(*args):
            changes[d, bins[score], 0] += 1
        last_tp, last_fp = 0, 0
        for score in sorted(set(f.pred[:, -1]), reverse=True):
            tp, fp = match_frame(*args, cutoff=score)
            changes[d, bins[score], 1:] += [tp - last_tp, fp - last_fp]
            last_tp, last_fp = tp, fp
    return totals, changes.cumsum(axis=1)


def ap40(total, counts):
    """Match the MonoDLE two-pass sampler, omitting recall bin zero."""
    if not total:
        return float("nan")
    if not len(counts):
        return 0.
    hits, tp, fp = counts.T
    recall = 0.
    ranks = []
    for rank in range(1, hits[-1] + 1):
        if rank < hits[-1] and (rank + 1) / total - recall < recall - rank / total:
            continue
        ranks.append(rank)
        recall += .025
    indices = np.searchsorted(hits, ranks)
    precision = tp[indices] / np.maximum(1, tp[indices] + fp[indices])
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(envelope[1:].sum() * 100 / 40)


def evaluate(frames, supplied_angles, replicates=1000):
    pairs = box_pairs(frames)
    selected = fixed_pairs(frames, pairs)
    n_drives = len({f.drive for f in frames})
    rng = np.random.RandomState(2027)
    weights = rng.multinomial(n_drives, np.full(n_drives, 1 / n_drives), size=replicates)
    results = []
    for angle in supplied_angles:
        iou = overlaps(pairs, angle)
        totals, counts = drive_counts(frames, pairs[-1], iou)
        score = ap40(totals.sum(), counts.sum(axis=0))
        draws = []
        if n_drives > 1:
            for w in weights:
                draws.append(ap40(w @ totals, np.tensordot(w, counts, axes=1)))
        results.append((score, np.asarray(draws), iou[selected]))
    return results
