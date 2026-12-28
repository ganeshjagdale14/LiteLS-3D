"""Whole-volume control (Section III-H): the segmentation network of LiteLS-3D without the localization stage.

Training: one random 144^3 patch of the whole volume per case and epoch, one patch in three centered on a tumor
voxel. Validation and test: sliding window over the whole volume (144^3 windows, 50% overlap, Gaussian weighting);
a BraTS volume of 240 x 240 x 155 voxels needs 3 x 3 x 2 = 18 windows. Loss, augmentation, optimizer, schedule and
number of epochs are those of LiteLS-3D, so the comparison isolates the effect of the localization.
"""
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .geometry import window_label, window_volume
from .io import load_case, load_label, load_raw_case
from .metrics import REGIONS, dice, labels_to_regions


# ------------------------------------------------------------------------------------------------- training data
def patch_start(shape, center, patch):
    """First voxel of a patch centered on `center`, moved inside the volume where possible."""
    return tuple(min(max(int(round(c - p / 2.0)), 0), max(n - p, 0)) for c, n, p in zip(center, shape, patch))


class PatchDataset(Dataset):
    """One random patch of the whole (normalized) volume per case and epoch."""

    def __init__(self, case_ids, cfg):
        self.case_ids, self.cfg = list(case_ids), cfg
        self.patch, self.fg = tuple(cfg.wholevolume.patch), cfg.wholevolume.foreground_fraction

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, i):
        case_dir = os.path.join(self.cfg.data.root, self.case_ids[i])
        volume, _ = load_case(case_dir, self.cfg)
        label = load_label(case_dir, self.cfg)
        tumor = np.argwhere(label > 0)
        if len(tumor) and random.random() < self.fg:
            center = tumor[random.randrange(len(tumor))]
        else:
            center = [random.uniform(p / 2.0, max(n - p / 2.0, p / 2.0)) for n, p in zip(label.shape, self.patch)]
        start = patch_start(label.shape, center, self.patch)
        return {"case_id": self.case_ids[i], "volume": window_volume(volume, start, self.patch, self.patch),
                "label": window_label(label, start, self.patch, self.patch)}


def patch_loader(cfg, case_ids):
    return DataLoader(PatchDataset(case_ids, cfg), batch_size=cfg.training.batch_size, shuffle=True,
                      num_workers=cfg.training.num_workers, pin_memory=True)


# ----------------------------------------------------------------------------------------------------- inference
def window_starts(size, patch, overlap=0.5):
    """Window positions along one axis: evenly spaced, with a step of at most (1 - overlap) x patch."""
    if size <= patch:
        return [0]
    n = int(math.ceil((size - patch) / (patch * (1 - overlap)))) + 1
    return [int(round(s)) for s in np.linspace(0, size - patch, n)]


def gaussian_weights(patch, device):
    """Gaussian importance map over one window, sigma = 1/8 of the window side."""
    axes = [np.exp(-0.5 * ((np.arange(p) - (p - 1) / 2.0) / (p / 8.0)) ** 2) for p in patch]
    g = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    g = g / g.max()
    return torch.from_numpy(np.maximum(g, g[g > 0].min()).astype(np.float32)).to(device)


def normalize_on_device(raw, device):
    """Per-sequence z-score over the brain voxels, on the device (as LiteLS3D._normalize)."""
    x = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32)).to(device, copy=True)
    for c in range(x.shape[0]):
        m = x[c] > 0
        if m.any():
            v = x[c][m]
            mu, sd = v.mean(), v.std(unbiased=False)
            if sd > 0:
                x[c] = (x[c] - mu) / sd
    return x


@torch.no_grad()
def sliding_window_predict(net, raw, patch, overlap=0.5, amp=False, device=None):
    """raw: (C, D, H, W) numpy array as loaded from disk (not normalized). The softmax probabilities of the
    overlapping windows are averaged with Gaussian weights. Returns (label map (D, H, W), number of windows)."""
    device = device or next(net.parameters()).device
    x = normalize_on_device(raw, device)
    shape = tuple(x.shape[1:])
    padded = tuple(max(n, p) for n, p in zip(shape, patch))              # only if a side is shorter than the patch
    if padded != shape:
        xp = torch.zeros((x.shape[0],) + padded, dtype=x.dtype, device=device)
        xp[:, :shape[0], :shape[1], :shape[2]] = x
        x = xp
    g = gaussian_weights(patch, device)
    probs, weight, n = None, torch.zeros(padded, device=device), 0
    use_amp = bool(amp) and device.type == "cuda"
    for z in window_starts(padded[0], patch[0], overlap):
        for y in window_starts(padded[1], patch[1], overlap):
            for w in window_starts(padded[2], patch[2], overlap):
                sl = (slice(z, z + patch[0]), slice(y, y + patch[1]), slice(w, w + patch[2]))
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = net(x[(slice(None),) + sl].unsqueeze(0))
                p = torch.softmax(logits[0].float(), dim=0)
                if probs is None:
                    probs = torch.zeros((p.shape[0],) + padded, device=device)
                probs[(slice(None),) + sl] += p * g
                weight[sl] += g
                n += 1
    lab = torch.argmax(probs / weight, dim=0)[:shape[0], :shape[1], :shape[2]]
    return lab.cpu().numpy().astype(np.int64), n


def whole_volume_dice(net, case_ids, cfg, device):
    """Mean Dice (WT, TC, ET) of sliding-window predictions on whole volumes; used to pick the best epoch."""
    net.eval()
    scores = []
    for cid in case_ids:
        case_dir = os.path.join(cfg.data.root, cid)
        raw, _ = load_raw_case(case_dir, cfg)
        pred, _ = sliding_window_predict(net, raw, tuple(cfg.wholevolume.patch), cfg.wholevolume.overlap,
                                         amp=cfg.training.amp, device=device)
        p, g = labels_to_regions(pred), labels_to_regions(load_label(case_dir, cfg))
        scores.append(np.mean([dice(p[r], g[r]) for r in REGIONS]))
    return float(np.mean(scores))
