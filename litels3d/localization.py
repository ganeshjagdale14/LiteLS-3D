"""From the localizer's probability map to a bounding box (Eqs. 2-4)."""
import numpy as np
import torch
from scipy import ndimage


@torch.no_grad()
def predict_probability(model, small_volume, tta=True):
    """small_volume: (1, 4, 64, 64, 64) tensor on the model's device -> (64, 64, 64) numpy probabilities.

    With tta, the probability is averaged over the input and its three single-axis flips (K = 4, Eq. 2).
    """
    prob = torch.sigmoid(model(small_volume).float())
    if tta:
        for axis in (2, 3, 4):
            prob = prob + torch.flip(torch.sigmoid(model(torch.flip(small_volume, dims=[axis])).float()), dims=[axis])
        prob = prob / 4.0
    return prob[0, 0].cpu().numpy()


def box_from_probability(prob, full_shape, threshold=0.4, min_voxels=8, rel_size=0.05):
    """Thresholds the map (Eq. 3), drops small isolated components and returns the bounding box of the rest,
    scaled to full-volume voxels (the first part of Eq. 4, before padding). None if nothing is found.

    A component is kept if it has at least `min_voxels` voxels and at least `rel_size` times the voxels of
    the largest one, so a stray false positive does not stretch the box but multifocal tumors are kept.
    If no voxel passes the threshold, the region above half of the peak probability is used, provided the
    peak is at least 0.05.
    """
    mask = prob > threshold
    if not mask.any():
        peak = float(prob.max())
        if peak < 0.05:
            return None
        mask = prob > 0.5 * peak
    labelled, _ = ndimage.label(mask)
    sizes = np.bincount(labelled.ravel())[1:]
    keep = np.nonzero(sizes >= max(min_voxels, rel_size * sizes.max()))[0] + 1
    if keep.size == 0:
        keep = np.array([int(np.argmax(sizes)) + 1])
    idx = np.argwhere(np.isin(labelled, keep))
    lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    box = []
    for a in range(3):
        scale = full_shape[a] / prob.shape[a]
        box += [int(max(0, np.floor(lo[a] * scale))), int(min(full_shape[a], np.ceil(hi[a] * scale)))]
    return tuple(box)


def localize(model, small_volume, full_shape, cfg):
    """Raw (unpadded) box in full-volume voxels; the whole volume if the localizer finds nothing."""
    lc = cfg.localizer
    prob = predict_probability(model, small_volume, tta=lc.tta)
    box = box_from_probability(prob, full_shape, lc.threshold, lc.min_component_voxels, lc.component_rel_size)
    return box if box is not None else (0, full_shape[0], 0, full_shape[1], 0, full_shape[2])
