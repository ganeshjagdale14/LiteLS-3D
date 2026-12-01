"""Turns a training checkpoint into a small release file with the network weights only.

    python scripts/export_weights.py --checkpoint runs/litels3d_seed0/checkpoint_best.pt \
                                     --kind segmenter --out weights/litels3d_segmenter_seed0.pt

Optimizer and RNG states are dropped, the file is checked by loading it into the network, and its SHA-256
is printed for weights/README.md. Works on the checkpoints of the original development code as well.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from litels3d.config import add_config_args, from_args
from litels3d.models import build_localizer, build_segmenter
from litels3d.utils import count_parameters, extract_state_dict, sha256


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--kind", required=True, choices=["localizer", "segmenter", "segresnet", "dynunet", "swinunetr"])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = from_args(args)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = extract_state_dict(ckpt)
    if args.kind == "localizer":
        model = build_localizer(cfg)
    elif args.kind == "segmenter":
        model = build_segmenter(cfg)
    else:
        from baselines.monai_models import BASELINES
        model = BASELINES[args.kind][0](cfg)
    model.load_state_dict(sd, strict=True)
    meta = {"kind": args.kind, "n_params": count_parameters(model), "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
            "best_val_dice": (ckpt.get("extra") or {}).get("best_val_dice") if isinstance(ckpt, dict) else None,
            "litels3d_version": "1.0.0"}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, args.out)
    print(f"saved {args.out} | {meta['n_params']:,} parameters | epoch {meta['epoch']} | "
          f"{os.path.getsize(args.out) / 2**20:.1f} MB\nsha256 {sha256(args.out)}")


if __name__ == "__main__":
    main()
