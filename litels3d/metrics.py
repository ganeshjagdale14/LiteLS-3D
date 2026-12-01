"""Voxel-wise metrics per region (Section III-I). WT = {1, 2, 3}, TC = {1, 3}, ET = {3}."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

REGIONS = ["WT", "TC", "ET"]
_SURFACE = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                     [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                     [[0, 0, 0], [0, 1, 0], [0, 0, 0]]])


def labels_to_regions(label_map):
    ncr, ed, et = label_map == 1, label_map == 2, label_map == 3
    return {"WT": ncr | ed | et, "TC": ncr | et, "ET": et}


def probs_to_region_probs(class_probs):
    """(B, 4, ...) softmax probabilities -> soft region probabilities (Eq. 13)."""
    ncr, ed, et = class_probs[:, 1], class_probs[:, 2], class_probs[:, 3]
    return {"WT": ncr + ed + et, "TC": ncr + et, "ET": et}


def dice(pred, gt, eps=1e-6):
    """Eq. (17). Two empty masks count as a perfect match (1.0)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0
    return float((2.0 * np.logical_and(pred, gt).sum() + eps) / (total + eps))


def hd95(pred, gt, spacing=(1.0, 1.0, 1.0)):
    """Eq. (18), in mm. 0 if both masks are empty; NaN if only one is empty (excluded from the mean)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() or not gt.any():
        return 0.0 if (not pred.any() and not gt.any()) else np.nan
    dt_pred = distance_transform_edt(~pred, sampling=spacing)
    dt_gt = distance_transform_edt(~gt, sampling=spacing)
    s_pred = pred & ~binary_erosion(pred, structure=_SURFACE)
    s_gt = gt & ~binary_erosion(gt, structure=_SURFACE)
    a, b = dt_gt[s_pred], dt_pred[s_gt]
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(max(np.percentile(a, 95), np.percentile(b, 95)))


def jaccard(pred, gt, eps=1e-6):
    pred, gt = pred.astype(bool), gt.astype(bool)
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else float((np.logical_and(pred, gt).sum() + eps) / (union + eps))


def sensitivity(pred, gt, eps=1e-6):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp, fn = np.logical_and(pred, gt).sum(), np.logical_and(~pred, gt).sum()
    return 1.0 if tp + fn == 0 else float((tp + eps) / (tp + fn + eps))


def specificity(pred, gt, eps=1e-6):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tn, fp = np.logical_and(~pred, ~gt).sum(), np.logical_and(pred, ~gt).sum()
    return 1.0 if tn + fp == 0 else float((tn + eps) / (tn + fp + eps))


def voxel_metrics(pred_labels, gt_labels, spacing=(1.0, 1.0, 1.0)):
    """One row: {WT_dice, WT_hd95, WT_jaccard, WT_sensitivity, WT_specificity, TC_..., ET_...}."""
    p, g = labels_to_regions(pred_labels), labels_to_regions(gt_labels)
    row = {}
    for r in REGIONS:
        row.update({f"{r}_dice": dice(p[r], g[r]), f"{r}_hd95": hd95(p[r], g[r], spacing),
                    f"{r}_jaccard": jaccard(p[r], g[r]), f"{r}_sensitivity": sensitivity(p[r], g[r]),
                    f"{r}_specificity": specificity(p[r], g[r])})
    return row
