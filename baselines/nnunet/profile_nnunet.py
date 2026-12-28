"""Cost of nnU-Net per case, measured like ours (Eq. 19): GMACs = patches per case x mirroring passes x
GMACs per patch, and end-to-end time of its own predictor from the loaded arrays to the label map.

    python baselines/nnunet/profile_nnunet.py --model <...3d_fullres folder> --set data.root=/data/BraTS2023-GLI
Writes runs/cost/nnunet.json and runs/cost/nnunet_nomirror.json; the values of the paper are in results/cost/.
"""
import argparse
import json
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from litels3d.config import add_config_args, from_args
from litels3d.flops import count_gmacs
from litels3d.io import find_file
from litels3d.splits import load_split


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--model", required=True)
    p.add_argument("--cases", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out-dir", default="runs/cost")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    args = p.parse_args()
    cfg = from_args(args)

    import torch
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window

    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    io = SimpleITKIO()
    ids = load_split(cfg)[args.split][: args.cases + args.warmup]
    imgs = [io.read_images([find_file(os.path.join(cfg.data.root, cid), cfg.data.suffixes[m]) for m in cfg.data.modalities])
            for cid in ids]
    os.makedirs(args.out_dir, exist_ok=True)
    for name, mirror in (("nnunet", True), ("nnunet_nomirror", False)):
        pr = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=mirror,
                             perform_everything_on_device=True, device=dev, verbose=False, allow_tqdm=False)
        pr.initialize_from_trained_model_folder(args.model, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
        patch = tuple(pr.configuration_manager.patch_size)
        net = pr.network.to(dev).eval()
        g_patch = count_gmacs(net, torch.randn(1, len(cfg.data.modalities), *patch, device=dev))
        axes = getattr(pr, "allowed_mirroring_axes", None) or (0, 1, 2)
        passes = 2 ** len(axes) if mirror else 1
        times, mems, tiles = [], [], []
        for i, (img, props) in enumerate(imgs):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            pr.predict_single_npy_array(img, props, None, None, False)
            torch.cuda.synchronize()
            nz = np.argwhere((img != 0).any(axis=0))                     # nnU-Net crops to the non-zero region
            shape = [max(int(s), q) for s, q in zip(nz.max(0) - nz.min(0) + 1, patch)]
            n_tiles = int(np.prod([len(s) for s in compute_steps_for_sliding_window(shape, patch, 0.5)]))
            if i >= args.warmup:
                times.append((time.perf_counter() - t0) * 1000)
                mems.append(torch.cuda.max_memory_allocated() / 2**20)
                tiles.append(n_tiles)
        res = {"name": name, "device": torch.cuda.get_device_name(0), "params": sum(q.numel() for q in net.parameters()),
               "patch": list(patch), "gmacs_per_patch": g_patch, "patches_per_case": float(np.mean(tiles)),
               "mirror_passes": passes, "gmacs_per_case": float(np.mean(tiles)) * passes * g_patch,
               "ms_per_case": float(np.mean(times)), "ms_std": float(np.std(times)), "peak_mb": float(np.max(mems)),
               "n_cases": len(times)}
        json.dump(res, open(os.path.join(args.out_dir, f"{name}.json"), "w"), indent=2)
        print(json.dumps(res, indent=2))
        del pr, net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
