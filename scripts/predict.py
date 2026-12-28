"""Segments cases with LiteLS-3D (or a baseline inside the same pipeline) and writes NIfTI label maps.

Labels follow the BraTS 2023 coding: 1 necrotic core, 2 edema, 3 enhancing tumor.

    # all cases under a folder (one sub-folder per case, BraTS file names)
    python scripts/predict.py --input /data/my_cases --output preds/mine \
        --localizer weights/litels3d_localizer.pt --segmenter weights/litels3d_segmenter_seed0.pt

    # the internal test set, ensemble of the three runs
    python scripts/predict.py --split test --output preds/internal_test/litels3d_ensemble \
        --localizer weights/litels3d_localizer.pt \
        --segmenter weights/litels3d_segmenter_seed0.pt weights/litels3d_segmenter_seed1.pt weights/litels3d_segmenter_seed2.pt

Options: --drop t1c sets one sequence to zero (missing-sequence test); with --box-from-complete, the window is still
placed with the complete scan and only the segmentation network misses the sequence; --gt-box uses the ground-truth box
instead of the localizer (analysis only); --arch segresnet|dynunet|swinunetr|hdcnet|dmfnet runs a baseline network.
"""
import argparse
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from litels3d.config import add_config_args, from_args
from litels3d.geometry import bbox_from_mask, full_box, pad_and_clip_box
from litels3d.io import find_cases, load_label, load_raw_case, save_label
from litels3d.models import SEGMENTER_ARCHS, segmenter_builder
from litels3d.pipeline import LiteLS3D
from litels3d.splits import load_split

from baselines.monai_models import BASELINES  # noqa: E402

ARCHS = SEGMENTER_ARCHS + list(BASELINES)


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="a folder of case folders, or one case folder")
    src.add_argument("--split", choices=["train", "val", "test"], help="cases of this split under data.root")
    p.add_argument("--output", required=True)
    p.add_argument("--localizer", required=True)
    p.add_argument("--segmenter", required=True, nargs="+", help="one file, or several for the ensemble")
    p.add_argument("--arch", default="litels3d", choices=ARCHS)
    p.add_argument("--drop", choices=["t1c", "t1n", "t2f", "t2w"], default=None)
    p.add_argument("--box-from-complete", action="store_true")
    p.add_argument("--gt-box", action="store_true")
    p.add_argument("--amp", action="store_true", help="mixed precision (the reported scores used fp32)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    cfg = from_args(args)

    if args.split:
        cases = {cid: os.path.join(cfg.data.root, cid) for cid in load_split(cfg)[args.split]}
    elif any(f.endswith(cfg.data.suffixes[cfg.data.modalities[0]]) for f in os.listdir(args.input)):
        cases = {os.path.basename(os.path.normpath(args.input)): args.input}
    else:
        cases = find_cases(args.input, cfg)
    builder = segmenter_builder(args.arch, cfg)
    model = LiteLS3D.from_weights(cfg, args.localizer, args.segmenter, amp=args.amp or None, segmenter_builder=builder)
    print(f"[predict] {len(cases)} cases | {len(args.segmenter)} network(s) | device {model.device} | -> {args.output}")
    t0 = time.time()
    for i, (cid, folder) in enumerate(cases.items()):
        out = os.path.join(args.output, f"{cid}.nii.gz")
        if os.path.exists(out) and not args.overwrite:
            continue
        raw, ref = load_raw_case(folder, cfg, drop=args.drop)
        box = None
        if args.gt_box:
            lab = load_label(folder, cfg)
            box = pad_and_clip_box(bbox_from_mask(lab) or full_box(lab.shape), lab.shape, cfg.localizer.box_padding,
                                   tuple(cfg.localizer.min_box_size))
        elif args.drop and args.box_from_complete:
            with torch.no_grad():
                box = model.box(model.normalized(load_raw_case(folder, cfg)[0]))
        save_label(model.predict(raw, box=box), ref, out)
        if (i + 1) % 10 == 0 or i + 1 == len(cases):
            print(f"[predict] {i + 1}/{len(cases)} | {(time.time() - t0) / (i + 1):.1f} s per case (incl. disk)")
    if model.device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
