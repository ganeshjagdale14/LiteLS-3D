"""Reading and writing BraTS cases.

Every volume is reoriented to the closest canonical (RAS) orientation on loading, so that cases stored
in different orientations are never silently misaligned. Predictions are written in the same canonical
space, with the matching affine, so they overlay correctly on the original scans in any NIfTI viewer.
"""
import glob
import os

import nibabel as nib
import numpy as np


def load_nifti_ras(path):
    """Returns (array float32, canonical image) for one NIfTI file."""
    img = nib.as_closest_canonical(nib.load(path))
    return np.asarray(img.dataobj, dtype=np.float32), img


def find_file(case_dir, suffix):
    case_id = os.path.basename(os.path.normpath(case_dir))
    path = os.path.join(case_dir, f"{case_id}{suffix}")
    if os.path.exists(path):
        return path
    matches = sorted(glob.glob(os.path.join(case_dir, f"*{suffix}")))
    if not matches:
        raise FileNotFoundError(f"no file ending in '{suffix}' in {case_dir}")
    return matches[0]


def load_raw_case(case_dir, cfg, drop=None):
    """The four sequences in cfg.data.modalities order as a (C, D, H, W) float32 array, NOT normalized.

    drop: name of a sequence (e.g. 't1c') whose voxels are set to zero, for the missing-sequence test.
    Also returns the canonical image of the first sequence (its affine is used to save predictions).
    """
    channels, ref = [], None
    for mod in cfg.data.modalities:
        arr, img = load_nifti_ras(find_file(case_dir, cfg.data.suffixes[mod]))
        if mod == drop:
            arr = np.zeros_like(arr)
        channels.append(arr)
        if ref is None:
            ref = img
    return np.stack(channels, axis=0), ref


def zscore_nonzero(volume):
    """Per-channel z-score over the non-zero (brain) voxels; background stays 0. volume: (C, D, H, W)."""
    out = np.empty_like(volume, dtype=np.float32)
    for c in range(volume.shape[0]):
        arr = volume[c].astype(np.float32)
        mask = arr > 0
        if mask.sum() > 0:
            mean, std = arr[mask].mean(), arr[mask].std()
            if std > 0:
                arr = (arr - mean) / std
        out[c] = arr
    return out


def load_case(case_dir, cfg, drop=None):
    """Normalized (C, D, H, W) volume and the reference canonical image."""
    raw, ref = load_raw_case(case_dir, cfg, drop=drop)
    return zscore_nonzero(raw), ref


def load_label(case_dir, cfg):
    """Integer label map (D, H, W) with values {0, 1, 2, 3}; any other value is set to background."""
    arr, _ = load_nifti_ras(find_file(case_dir, cfg.data.label_suffix))
    arr = np.round(arr).astype(np.int64)
    arr[arr > 3] = 0
    return arr


def load_prediction(path, label_map=None):
    """A saved prediction, reoriented to canonical space. label_map remaps label values (e.g. nnU-Net's coding)."""
    img = nib.as_closest_canonical(nib.load(path))
    pred = np.asarray(img.dataobj).astype(np.int64)
    if label_map is not None:
        pred = np.asarray(label_map)[pred]
    return pred


def save_label(pred, ref_img, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = nib.Nifti1Image(pred.astype(np.uint8), ref_img.affine)
    out.set_qform(ref_img.affine, code=1)
    out.set_sform(ref_img.affine, code=1)
    nib.save(out, path)


def find_cases(root, cfg, max_depth=2):
    """{case_id: folder} for every folder under root (up to max_depth levels) that holds all four sequences."""
    first_suffix = cfg.data.suffixes[cfg.data.modalities[0]]
    out = {}
    for path in glob.glob(os.path.join(root, "**", f"*{first_suffix}"), recursive=True):
        folder = os.path.dirname(path)
        if os.path.relpath(folder, root).count(os.sep) <= max_depth:
            out[os.path.basename(folder)] = folder
    return dict(sorted(out.items()))
