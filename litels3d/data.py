"""Training data for both networks."""
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .geometry import bbox_from_mask, full_box, jitter_box, pad_and_clip_box, plan_window, window_label, window_volume
from .io import load_case, load_label


def resize_volume(volume, size):
    """(C, D, H, W) numpy -> (C, *size) float tensor, trilinear."""
    return F.interpolate(torch.from_numpy(volume).unsqueeze(0), size=tuple(size), mode="trilinear",
                         align_corners=False).squeeze(0)


# ------------------------------------------------------------------------------------------------ localizer
def build_cache_entry(case_dir, cfg):
    """The 64^3 copy of one case: volume (float16), whole-tumor mask, tight ground-truth box, full shape."""
    volume, _ = load_case(case_dir, cfg)
    label = load_label(case_dir, cfg)
    size = tuple(cfg.localizer.input_size)
    small = resize_volume(volume, size).numpy().astype(np.float16)
    wt = torch.from_numpy((label > 0).astype(np.float32))[None, None]
    fraction = F.interpolate(wt, size=size, mode="area")[0, 0].numpy()
    mask = (fraction >= cfg.localizer.cache_mask_fraction).astype(np.uint8)
    if mask.sum() == 0 and (label > 0).any():                  # a very small tumor: keep its strongest voxels
        mask = (fraction >= fraction.max() * 0.5).astype(np.uint8)
    box = bbox_from_mask(label) or full_box(label.shape)
    return {"volume": small, "mask": mask, "gt_box": np.array(box, dtype=np.int64),
            "full_shape": np.array(label.shape, dtype=np.int64)}


class LocalizerCacheDataset(Dataset):
    def __init__(self, case_ids, cache_dir):
        self.case_ids, self.cache_dir = list(case_ids), cache_dir

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, i):
        path = os.path.join(self.cache_dir, f"{self.case_ids[i]}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing: run scripts/build_localizer_cache.py first")
        with np.load(path) as d:
            return {"case_id": self.case_ids[i], "volume": torch.from_numpy(d["volume"].astype(np.float32)),
                    "mask": torch.from_numpy(d["mask"].astype(np.int64)),
                    "gt_box": torch.from_numpy(d["gt_box"]), "full_shape": torch.from_numpy(d["full_shape"])}


# ------------------------------------------------------------------------------------------------ segmenter
class WindowDataset(Dataset):
    """The 144^3 native-resolution window around the ground-truth box, and its labels.

    Training: the tight box is randomly shifted and rescaled (box jitter), and the 18% padding is multiplied
    by a random factor in [0.7, 1.3], so that the network tolerates the errors of the localizer.
    Validation: the tight box with the fixed padding.
    """

    def __init__(self, case_ids, cfg, training):
        self.case_ids, self.cfg, self.training = list(case_ids), cfg, training
        self.size = tuple(cfg.segmenter.window)

    def __len__(self):
        return len(self.case_ids)

    def __getitem__(self, i):
        cfg, cid = self.cfg, self.case_ids[i]
        case_dir = os.path.join(cfg.data.root, cid)
        volume, _ = load_case(case_dir, cfg)
        label = load_label(case_dir, cfg)
        shape = label.shape
        box = bbox_from_mask(label) or full_box(shape)
        pad = cfg.localizer.box_padding
        if self.training and cfg.training.box_jitter:
            box = jitter_box(box, shape, cfg.training.box_jitter_shift, tuple(cfg.training.box_jitter_scale))
        if self.training:
            pad = pad * random.uniform(*cfg.training.padding_jitter)
        box = pad_and_clip_box(box, shape, pad, tuple(cfg.localizer.min_box_size))
        start, window = plan_window(box, self.size)
        return {"case_id": cid, "volume": window_volume(volume, start, window, self.size),
                "label": window_label(label, start, window, self.size)}


def window_loaders(cfg, split):
    kw = dict(num_workers=cfg.training.num_workers, pin_memory=True)
    train = DataLoader(WindowDataset(split["train"], cfg, training=True), batch_size=cfg.training.batch_size,
                       shuffle=True, **kw)
    val = DataLoader(WindowDataset(split["val"], cfg, training=False), batch_size=1, shuffle=False, **kw)
    return train, val
