"""Lesion-wise Dice and HD95 following the BraTS 2023 rules, and the small-component clean-up.

This is our own implementation of the rules, used to choose the clean-up size on the validation set. The lesion-wise
scores in the paper come from the official code (scripts/official_lesionwise.py). The rules:
  1. Ground-truth lesions are 26-connected components; lesions that touch after a 3-voxel dilation are merged.
  2. Ground-truth lesions smaller than 50 voxels are ignored (and the predictions touching them are not penalized).
  3. Each lesion is scored against the predicted components that touch its dilated zone. A missed lesion
     scores Dice 0 and HD95 374 mm.
  4. Every predicted component that touches no ground-truth lesion is a false positive: Dice 0, HD95 374 mm.
  5. The case score is the average over lesions and false positives. An empty ground truth with an empty
     prediction scores Dice 1, HD95 0.
"""
import numpy as np
from scipy import ndimage

from .metrics import REGIONS, dice, hd95, labels_to_regions

STRUCT = ndimage.generate_binary_structure(3, 3)            # 26-connectivity

# name -> minimum component size (voxels) for WT, TC and ET; cc200 was chosen on the validation set
CLEANUP_VARIANTS = {
    "none": (0, 0, 0), "cc50": (50, 50, 50), "cc100": (100, 100, 100), "cc200": (200, 200, 200),
    "cc500": (500, 500, 500), "wt200_tc100_et50": (200, 100, 50),
}


def _local_hd95(a, b, margin=3):
    idx = np.argwhere(a | b)
    lo, hi = np.maximum(idx.min(0) - margin, 0), idx.max(0) + margin + 1
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    return hd95(a[sl], b[sl])


def lesionwise_scores(pred, gt, dilation=3, min_lesion=50, miss_hd95=374.0):
    """pred, gt: boolean masks of one region -> (Dice, HD95, n_lesions, n_false_positives)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not gt.any():
        return (1.0, 0.0, 0, 0) if not pred.any() else (0.0, miss_hd95, 0, 1)
    pred_cc, n_pred = ndimage.label(pred, structure=STRUCT)
    zones, n_zones = ndimage.label(ndimage.binary_dilation(gt, structure=STRUCT, iterations=dilation), structure=STRUCT)
    dices, hds, touched = [], [], set()
    for k in range(1, n_zones + 1):
        zone = zones == k
        lesion = gt & zone
        ids = np.unique(pred_cc[zone])
        ids = ids[ids > 0]
        touched.update(int(i) for i in ids)
        if lesion.sum() < min_lesion:
            continue
        if ids.size == 0:
            dices.append(0.0)
            hds.append(miss_hd95)
            continue
        p = np.isin(pred_cc, ids)
        dices.append(dice(p, lesion))
        hds.append(_local_hd95(p, lesion))
    n_fp = sum(1 for i in range(1, n_pred + 1) if i not in touched)
    n = len(dices) + n_fp
    if n == 0:
        return 1.0, 0.0, 0, 0
    return float(sum(dices) / n), float((sum(hds) + miss_hd95 * n_fp) / n), len(dices), n_fp


def remove_small_components(pred, min_wt, min_tc, min_et):
    """Removes predicted components below the given sizes while keeping the labels nested: a small ET
    component becomes necrotic core, a small core component becomes edema, a small tumor component is removed."""
    out = pred.copy()
    for k, (min_size, new_label) in enumerate(((min_et, 1), (min_tc, 2), (min_wt, 0))):
        if min_size <= 0:
            continue
        mask = out == 3 if k == 0 else (np.isin(out, [1, 3]) if k == 1 else out > 0)
        cc, n = ndimage.label(mask, structure=STRUCT)
        if n == 0:
            continue
        small = np.nonzero(np.bincount(cc.ravel()) < min_size)[0]
        small = small[small > 0]
        if small.size:
            out[np.isin(cc, small)] = new_label
    return out


def lesionwise_metrics(pred_labels, gt_labels, variant="none", **kw):
    """One row {WT_dice, WT_hd95, WT_lesions, WT_false_pos, ...} after the given clean-up variant."""
    p = labels_to_regions(remove_small_components(pred_labels, *CLEANUP_VARIANTS[variant]))
    g = labels_to_regions(gt_labels)
    row = {}
    for r in REGIONS:
        d, h, nl, nf = lesionwise_scores(p[r], g[r], **kw)
        row.update({f"{r}_dice": d, f"{r}_hd95": h, f"{r}_lesions": nl, f"{r}_false_pos": nf})
    return row
