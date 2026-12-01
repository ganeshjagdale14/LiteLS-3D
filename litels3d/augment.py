"""On-the-fly augmentation, applied on the device to each training batch (Section III-G).

Random flips per axis, a combined rotation (up to 15 degrees per axis) and isotropic scaling, a per-channel
intensity scale and shift, and Gaussian noise. Images are resampled trilinearly, labels with nearest
neighbour. Only ever applied to training batches.
"""
import math
import random

import torch
import torch.nn.functional as F


def _flip(v, l, a):
    for axis in range(3):
        if random.random() < a.flip_prob:
            v, l = torch.flip(v, dims=[axis + 2]), torch.flip(l, dims=[axis + 1])
    return v, l


def _rotation(ax, ay, az, device):
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32, device=device)
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32, device=device)
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32, device=device)
    return rz @ ry @ rx


def _affine(v, l, a):
    if random.random() >= a.affine_prob:
        return v, l
    max_angle = math.radians(a.rotation_degrees)
    angles = [random.uniform(-max_angle, max_angle) for _ in range(3)]
    scale = random.uniform(*a.scale_range)
    theta = torch.zeros(1, 3, 4, dtype=torch.float32, device=v.device)
    theta[0, :3, :3] = _rotation(*angles, device=v.device) / scale
    grid = F.affine_grid(theta, size=v.shape, align_corners=False)
    v = F.grid_sample(v, grid, mode="bilinear", padding_mode="border", align_corners=False)
    l = F.grid_sample(l.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return v, l.squeeze(1).long()


def _intensity(v, a):
    c = v.shape[1]
    if random.random() < a.intensity_prob:
        scale = torch.empty(1, c, 1, 1, 1, device=v.device).uniform_(*a.intensity_scale_range)
        shift = torch.empty(1, c, 1, 1, 1, device=v.device).uniform_(*a.intensity_shift_range)
        v = v * scale + shift
    if random.random() < a.noise_prob:
        v = v + torch.randn_like(v) * random.uniform(0.0, a.noise_std_max)
    return v


@torch.no_grad()
def augment_batch(volume, label, aug_cfg):
    """volume (B, C, D, H, W), label (B, D, H, W); each sample gets its own random transform."""
    vs, ls = [], []
    for b in range(volume.shape[0]):
        v, l = _flip(volume[b:b + 1], label[b:b + 1], aug_cfg)
        v, l = _affine(v, l, aug_cfg)
        vs.append(_intensity(v, aug_cfg))
        ls.append(l)
    return torch.cat(vs, dim=0), torch.cat(ls, dim=0).to(label.dtype)
