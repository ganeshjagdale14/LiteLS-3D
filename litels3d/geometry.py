"""Bounding boxes and the native-resolution window (Sections III-C and III-D).

A box is (z0, z1, y0, y1, x0, x1) in voxel indices of the full volume, upper bounds exclusive.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F


def bbox_from_mask(mask):
    idx = np.argwhere(mask > 0)
    if idx.size == 0:
        return None
    lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    return (int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))


def full_box(shape):
    return (0, shape[0], 0, shape[1], 0, shape[2])


def pad_and_clip_box(box, shape, pad_fraction=0.18, min_size=(32, 32, 32)):
    """Grows the box by pad_fraction of its length on each side, clips it to the volume, enforces a minimum size."""
    out = []
    for a in range(3):
        lo, hi = box[2 * a], box[2 * a + 1]
        pad = int(round((hi - lo) * pad_fraction))
        lo, hi = max(0, lo - pad), min(shape[a], hi + pad)
        if hi - lo < min_size[a]:
            deficit = min_size[a] - (hi - lo)
            lo, hi = max(0, lo - deficit // 2), min(shape[a], hi + deficit - deficit // 2)
        out += [lo, hi]
    return tuple(out)


def jitter_box(box, shape, shift=0.10, scale=(0.9, 1.1), rng=random):
    """Random shift and rescaling of a box, per axis, to imitate localizer errors during training."""
    out = []
    for a in range(3):
        lo, hi = box[2 * a], box[2 * a + 1]
        extent = hi - lo
        center = (lo + hi) / 2.0 + rng.uniform(-shift, shift) * extent
        new_extent = extent * rng.uniform(*scale)
        new_lo, new_hi = int(round(center - new_extent / 2.0)), int(round(center + new_extent / 2.0))
        new_lo, new_hi = max(0, new_lo), min(shape[a], new_hi)
        if new_hi - new_lo < 2:
            new_lo, new_hi = lo, hi
        out += [new_lo, new_hi]
    return tuple(out)


def plan_window(box, size):
    """Start and size (in original voxels) of the window centered on the box, Eq. (5).

    The window equals `size` unless the box is longer along some axis; then it is enlarged by the smallest
    factor that makes the box fit (and later resampled to `size`).
    """
    extents = [box[2 * a + 1] - box[2 * a] for a in range(3)]
    factor = max(1.0, max(e / s for e, s in zip(extents, size)))
    window = tuple(int(round(s * factor)) for s in size)
    center = [(box[2 * a] + box[2 * a + 1]) / 2.0 for a in range(3)]
    start = tuple(int(round(c - w / 2.0)) for c, w in zip(center, window))
    return start, window


def _slices(start, window, shape):
    """Matching slices into the volume and into the window (parts outside the volume are skipped)."""
    vol, win = [], []
    for a in range(3):
        lo, hi = max(start[a], 0), min(start[a] + window[a], shape[a])
        if hi <= lo:
            return None
        vol.append(slice(lo, hi))
        win.append(slice(lo - start[a], hi - start[a]))
    return tuple(vol), tuple(win)


def extract_window(array, start, window):
    """Cuts the window out of a (C, D, H, W) or (D, H, W) array; zeros outside the volume."""
    lead = array.ndim - 3
    out = np.zeros(array.shape[:lead] + tuple(window), dtype=array.dtype)
    s = _slices(start, window, array.shape[lead:])
    if s is not None:
        out[(Ellipsis,) + s[1]] = array[(Ellipsis,) + s[0]]
    return out


def window_volume(volume, start, window, size):
    """(C, D, H, W) numpy volume -> float tensor (C, *size); trilinear resampling only if window != size."""
    cut = torch.from_numpy(extract_window(volume, start, window))
    if tuple(window) != tuple(size):
        cut = F.interpolate(cut.unsqueeze(0), size=tuple(size), mode="trilinear", align_corners=False).squeeze(0)
    return cut


def window_label(label, start, window, size):
    """(D, H, W) integer numpy label -> long tensor (*size); nearest-neighbour if window != size."""
    cut = torch.from_numpy(extract_window(label, start, window))
    if tuple(window) != tuple(size):
        cut = F.interpolate(cut.float()[None, None], size=tuple(size), mode="nearest")[0, 0]
    return cut.long()


def paste_window(pred_window, start, shape):
    """Places a window prediction (in original voxel size) into an all-background volume of `shape`."""
    full = np.zeros(shape, dtype=np.int64)
    s = _slices(start, pred_window.shape, shape)
    if s is not None:
        full[s[0]] = pred_window[s[1]]
    return full
