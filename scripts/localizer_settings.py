"""Sensitivity of LiteLS-3D to the settings of the localization stage (Section IV-D, Table 7).

    python scripts/localizer_settings.py --split val --localizer weights/litels3d_localizer.pt \
        --segmenter weights/litels3d_segmenter_seed0.pt --set data.root=/data/BraTS2023-GLI

One setting is changed at a time from the default of the paper. For every case and setting, the Dice and HD95, the
window size and the part of the ground-truth tumor outside the window are written to
results/localizer_settings/<split>_per_case.csv; analysis/make_tables.py turns them into Table 7.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from litels3d.config import add_config_args, from_args
from litels3d.geometry import bbox_from_mask, full_box, pad_and_clip_box, plan_window
from litels3d.io import load_label, load_raw_case
from litels3d.localization import box_from_probability, predict_probability
from litels3d.metrics import voxel_metrics
from litels3d.pipeline import LiteLS3D
from litels3d.splits import load_split

DEFAULT = {"tau": 0.4, "rho": 0.18, "components": (8, 0.05), "flips": True, "true_box": False}
SETTINGS = [("default", {}), ("tau 0.2", {"tau": 0.2}), ("tau 0.3", {"tau": 0.3}), ("tau 0.5", {"tau": 0.5}),
            ("tau 0.6", {"tau": 0.6}), ("rho 0.1", {"rho": 0.10}), ("rho 0.25", {"rho": 0.25}), ("rho 0.35", {"rho": 0.35}),
            ("components: keep all", {"components": (1, 0.0)}), ("components: largest only", {"components": (1, 1.0)}),
            ("no flip TTA", {"flips": False}), ("ground-truth box", {"true_box": True})]


def tumor_outside(label, start, window):
    """Ground-truth tumor voxels outside the window: (number, fraction of the tumor)."""
    tumor = label > 0
    total = int(tumor.sum())
    if total == 0:
        return 0, 0.0
    sl = tuple(slice(max(s, 0), max(max(s, 0), min(s + w, n))) for s, w, n in zip(start, window, label.shape))
    out = total - int(tumor[sl].sum())
    return out, out / total


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--localizer", required=True)
    p.add_argument("--segmenter", required=True)
    p.add_argument("--out-dir", default="results/localizer_settings")
    args = p.parse_args()
    cfg = from_args(args)
    model = LiteLS3D.from_weights(cfg, args.localizer, args.segmenter)
    ids, rows = load_split(cfg)[args.split], []
    for i, cid in enumerate(ids):
        folder = os.path.join(cfg.data.root, cid)
        raw, label = load_raw_case(folder, cfg)[0], load_label(folder, cfg)
        x = model.normalized(raw)
        small = F.interpolate(x.unsqueeze(0), size=tuple(cfg.localizer.input_size), mode="trilinear", align_corners=False)
        prob = {t: predict_probability(model.localizer, small, tta=t) for t in (True, False)}
        done = {}                                                    # settings that give the same window share a prediction
        for name, change in SETTINGS:
            s = {**DEFAULT, **change}
            box = (bbox_from_mask(label) if s["true_box"] else
                   box_from_probability(prob[s["flips"]], label.shape, s["tau"], *s["components"]))
            fallback = box is None
            box = pad_and_clip_box(box or full_box(label.shape), label.shape, s["rho"], tuple(cfg.localizer.min_box_size))
            start, window = plan_window(box, tuple(cfg.segmenter.window))
            if (start, window) not in done:
                done[(start, window)] = voxel_metrics(model.predict(raw, box=box), label)
            m, (n_out, f_out) = done[(start, window)], tumor_outside(label, start, window)
            rows.append({"setting": name, "patient_id": cid, "fallback": int(fallback),
                         "window_larger_than_144": int(window != tuple(cfg.segmenter.window)), "window": "x".join(map(str, window)),
                         "wt_voxels_outside": n_out, "wt_fraction_outside": f_out,
                         **{f"{r}_{k}": m[f"{r}_{k}"] for r in ("WT", "TC", "ET") for k in ("dice", "hd95")}})
        if (i + 1) % 25 == 0 or i + 1 == len(ids):
            print(f"[settings] {i + 1}/{len(ids)}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{args.split}_per_case.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {args.out_dir}/{args.split}_per_case.csv")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
