"""Whole-volume control (Section III-H): trains the segmentation network of LiteLS-3D on random patches of the
whole volume, without the localizer, to separate the effect of the localization from that of the network.

    python scripts/train_wholevolume.py --seed 0 --set data.root=/data/BraTS2023-GLI

Same network, loss, augmentation, optimizer, schedule and number of epochs as LiteLS-3D; only the input
changes: random 144^3 patches of the whole volume (one in three centered on a tumor voxel) instead of the window
around the tumor. After every epoch the validation cases are segmented with the sliding window. Predict with scripts/predict_wholevolume.py. Resumable: stop with Ctrl+C and run the same command.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from litels3d.config import add_config_args, from_args
from litels3d.models import SEGMENTER_ARCHS, build_segmenter
from litels3d.splits import load_split
from litels3d.training import train_segmentation
from litels3d.utils import get_device, seed_everything
from litels3d.wholevolume import patch_loader, whole_volume_dice


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--arch", default="litels3d", choices=SEGMENTER_ARCHS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None, help="default: wholevolume_<arch>_seed<seed>")
    args = p.parse_args()
    cfg = from_args(args)
    seed_everything(args.seed)
    run = args.run_name or f"wholevolume_{args.arch}_seed{args.seed}"
    model, lr = build_segmenter(cfg, args.arch), cfg.training.lr
    device = get_device(cfg.inference.device)
    split = load_split(cfg)
    train_segmentation(model.to(device), patch_loader(cfg, split["train"]), None, cfg, os.path.join(cfg.output_dir, run), lr, device,
                       meta={"name": run, "arch": args.arch, "seed": args.seed, "mode": "wholevolume",
                             "patch": list(cfg.wholevolume.patch)},
                       validate=lambda net: whole_volume_dice(net, split["val"], cfg, device))


if __name__ == "__main__":
    main()
