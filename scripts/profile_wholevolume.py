"""Cost per case of the whole-volume control, measured exactly like scripts/profile_cost.py (Section III-I).

    python scripts/profile_wholevolume.py --name wholevolume --segmenter runs/wholevolume_litels3d_seed0/checkpoint_best.pt \
        --set data.root=/data/BraTS2023-GLI

Time runs from the four arrays in memory to the label map in memory (disk excluded), batch size 1, mixed
precision on a GPU, mean over --cases validation cases after --warmup cases. GMACs per case = number of windows
(18 for a BraTS volume) x GMACs of one 144^3 window, as Eq. (19). Writes runs/cost/<name>.json.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from litels3d.config import add_config_args, from_args
from litels3d.flops import count_gmacs
from litels3d.io import load_raw_case
from litels3d.models import SEGMENTER_ARCHS, build_segmenter
from litels3d.splits import load_split
from litels3d.utils import count_parameters, get_device, load_weights
from litels3d.wholevolume import sliding_window_predict


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--name", required=True)
    p.add_argument("--segmenter", required=True)
    p.add_argument("--arch", default="litels3d", choices=SEGMENTER_ARCHS)
    p.add_argument("--cases", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--out-dir", default="runs/cost")
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    cfg = from_args(args)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = get_device(cfg.inference.device)
    net = load_weights(build_segmenter(cfg, args.arch), args.segmenter).to(dev).eval()
    torch.backends.cudnn.benchmark = True
    patch, overlap = tuple(cfg.wholevolume.patch), cfg.wholevolume.overlap
    g_patch = count_gmacs(net, torch.randn(1, len(cfg.data.modalities), *patch, device=dev))
    ids = load_split(cfg)[args.split][: args.cases + args.warmup]
    raws = [load_raw_case(os.path.join(cfg.data.root, cid), cfg)[0] for cid in ids]
    times, mems, counts = [], [], []
    for i, raw in enumerate(raws):
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        _, n = sliding_window_predict(net, raw, patch, overlap, amp=True, device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if i >= args.warmup:
            times.append((time.perf_counter() - t0) * 1000)
            mems.append(torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else float("nan"))
            counts.append(n)
    res = {"name": args.name, "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "params": count_parameters(net), "params_localizer": 0, "params_segmenter": count_parameters(net),
           "gmacs_per_window": g_patch, "windows_per_case": float(np.mean(counts)),
           "gmacs_per_case": float(np.mean(counts)) * g_patch,
           "ms_per_case": float(np.mean(times)), "ms_std": float(np.std(times)), "peak_mb": float(np.max(mems)),
           "n_cases": len(times), "split": args.split, "threads": torch.get_num_threads()}
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(args.out_dir, f"{args.name}.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
