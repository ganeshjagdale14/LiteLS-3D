"""Trains the segmentation network (or a baseline) on 144^3 native-resolution windows (Section III-G).

    python scripts/train_segmenter.py --set data.root=/data/BraTS2023-GLI                     # LiteLS-3D, run 1
    python scripts/train_segmenter.py --seed 1 --set data.root=/data/BraTS2023-GLI            # run 2
    python scripts/train_segmenter.py --seed 2 --set data.root=/data/BraTS2023-GLI            # run 3
    python scripts/train_segmenter.py --arch segresnet --set data.root=/data/BraTS2023-GLI    # a baseline
    python scripts/train_segmenter.py --arch hdcnet --seed 0 --set data.root=/data/BraTS2023-GLI  # HDC-Net (also dmfnet)

Resumable: stop with Ctrl+C and run the same command again. In the paper, run 1 was trained without a fixed
seed and runs 2 and 3 with seeds 1 and 2.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from litels3d.config import add_config_args, from_args
from litels3d.data import window_loaders
from litels3d.models import SEGMENTER_ARCHS, build_segmenter
from litels3d.splits import load_split
from litels3d.training import train_segmentation
from litels3d.utils import get_device, seed_everything

from baselines.monai_models import BASELINES  # noqa: E402

ARCHS = SEGMENTER_ARCHS + list(BASELINES)


def build(arch, cfg):
    """(network, learning rate). LiteLS-3D uses cfg.training.lr; baselines come from
    baselines/monai_models.py with their own learning rates."""
    if arch in SEGMENTER_ARCHS:
        return build_segmenter(cfg, arch), cfg.training.lr
    builder, lr = BASELINES[arch]
    return builder(cfg), lr


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--arch", default="litels3d", choices=ARCHS)
    p.add_argument("--seed", type=int, default=None, help="random seed (default: none)")
    p.add_argument("--run-name", default=None, help="default: <arch>_seed<seed>")
    args = p.parse_args()
    cfg = from_args(args)
    if args.seed is not None:
        seed_everything(args.seed)
    run = args.run_name or f"{args.arch}_seed{args.seed if args.seed is not None else 0}"
    device = get_device(cfg.inference.device)
    model, lr = build(args.arch, cfg)
    train_loader, val_loader = window_loaders(cfg, load_split(cfg))
    train_segmentation(model.to(device), train_loader, val_loader, cfg, os.path.join(cfg.output_dir, run), lr, device,
                       meta={"name": run, "arch": args.arch, "seed": args.seed, "window": list(cfg.segmenter.window)})


if __name__ == "__main__":
    main()
