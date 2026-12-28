"""Segments cases with the whole-volume control network (no localizer, sliding window) and writes NIfTI maps.

    python scripts/predict_wholevolume.py --split test --output preds/internal_test/wholevolume_seed0 \
        --segmenter runs/wholevolume_litels3d_seed0/checkpoint_best.pt --set data.root=/data/BraTS2023-GLI

Then score with scripts/evaluate.py exactly as for the other models. Like the reported scores, inference runs in
fp32 unless --amp is given.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from litels3d.config import add_config_args, from_args
from litels3d.io import load_raw_case, save_label
from litels3d.models import SEGMENTER_ARCHS, build_segmenter
from litels3d.splits import load_split
from litels3d.utils import get_device, load_weights
from litels3d.wholevolume import sliding_window_predict


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--output", required=True)
    p.add_argument("--segmenter", required=True, help="checkpoint_best.pt of train_wholevolume.py, or exported weights")
    p.add_argument("--arch", default="litels3d", choices=SEGMENTER_ARCHS)
    p.add_argument("--drop", choices=["t1c", "t1n", "t2f", "t2w"], default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    cfg = from_args(args)
    device = get_device(cfg.inference.device)
    net = load_weights(build_segmenter(cfg, args.arch), args.segmenter).to(device).eval()
    cases = load_split(cfg)[args.split]
    patch, overlap = tuple(cfg.wholevolume.patch), cfg.wholevolume.overlap
    print(f"[predict-wv] {len(cases)} cases | window {patch} overlap {overlap} | device {device}")
    t0, counts = time.time(), []
    for i, cid in enumerate(cases):
        out = os.path.join(args.output, f"{cid}.nii.gz")
        if os.path.exists(out) and not args.overwrite:
            continue
        raw, ref = load_raw_case(os.path.join(cfg.data.root, cid), cfg, drop=args.drop)
        lab, n = sliding_window_predict(net, raw, patch, overlap, amp=args.amp, device=device)
        save_label(lab, ref, out)
        counts.append(n)
        if (i + 1) % 10 == 0 or i + 1 == len(cases):
            print(f"[predict-wv] {i + 1}/{len(cases)} | {(time.time() - t0) / len(counts):.1f} s per case (incl. disk) "
                  f"| {np.mean(counts):.1f} windows per case")


if __name__ == "__main__":
    main()
