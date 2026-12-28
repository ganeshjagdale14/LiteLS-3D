"""Cost of one case, measured as in Section III-I: parameters, GMACs, end-to-end time and peak GPU memory.

    python scripts/profile_cost.py --name litels3d --localizer weights/litels3d_localizer.pt \
        --segmenter weights/litels3d_segmenter_seed0.pt --set data.root=/data/BraTS2023-GLI
    python scripts/profile_cost.py --name litels3d_ensemble --localizer ... --segmenter s0.pt s1.pt s2.pt ...
    python scripts/profile_cost.py --name segresnet --arch segresnet --localizer ... --segmenter segresnet.pt ...

Time runs from the four arrays in memory to the label map in memory (reading from disk is excluded), with
batch size 1 and mixed precision on a GPU (32-bit on a CPU), averaged over --cases validation cases (--split) after --warmup cases. GMACs are counted
with litels3d/flops.py: the segmentation network(s) on one 144^3 window plus K localizer passes on 64^3.
Writes runs/cost/<name>.json; the values of the paper are in results/cost/timings.csv and operations.csv.
"""
import argparse
import json
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from litels3d.config import add_config_args, from_args
from litels3d.flops import count_gmacs
from litels3d.io import load_raw_case
from litels3d.models import SEGMENTER_ARCHS, segmenter_builder
from litels3d.pipeline import LiteLS3D
from litels3d.splits import load_split
from litels3d.utils import count_parameters

from baselines.monai_models import BASELINES  # noqa: E402

ARCHS = SEGMENTER_ARCHS + list(BASELINES)


def gmacs(model, shape, device):
    return count_gmacs(model, torch.randn(1, *shape, device=device))


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--name", required=True)
    p.add_argument("--localizer", required=True)
    p.add_argument("--segmenter", required=True, nargs="+")
    p.add_argument("--arch", default="litels3d", choices=ARCHS)
    p.add_argument("--cases", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out-dir", default="runs/cost")
    p.add_argument("--split", default="val", choices=["train", "val", "test"],
                   help="cases used for timing (labels are not read); validation keeps the test set untouched")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = library default); recorded in the json")
    args = p.parse_args()
    cfg = from_args(args)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    builder = segmenter_builder(args.arch, cfg)
    model = LiteLS3D.from_weights(cfg, args.localizer, args.segmenter, amp=True, segmenter_builder=builder)
    dev = model.device
    if dev.type != "cuda":
        print("no GPU found: timing on the CPU in 32-bit (paper: --cases 5 --warmup 1 --threads 20, and --threads 4)")
    torch.backends.cudnn.benchmark = True

    c = len(cfg.data.modalities)
    seg_g = gmacs(model.seg_nets[0], (c, *cfg.segmenter.window), dev)
    loc_g = gmacs(model.localizer, (c, *cfg.localizer.input_size), dev)
    passes = 4 if cfg.localizer.tta else 1
    total_g = None if seg_g is None or loc_g is None else seg_g * len(model.seg_nets) + loc_g * passes

    ids = load_split(cfg)[args.split][: args.cases + args.warmup]
    raws = [load_raw_case(os.path.join(cfg.data.root, cid), cfg)[0] for cid in ids]
    times, mems = [], []
    for i, raw in enumerate(raws):
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model.predict(raw)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if i >= args.warmup:
            times.append((time.perf_counter() - t0) * 1000)
            mems.append(torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else float("nan"))
    res = {"name": args.name, "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "params": count_parameters(model.localizer) + sum(count_parameters(n) for n in model.seg_nets),
           "params_localizer": count_parameters(model.localizer),
           "params_segmenter": sum(count_parameters(n) for n in model.seg_nets),
           "gmacs_segmenter_per_window": seg_g, "gmacs_localizer_per_pass": loc_g, "localizer_passes": passes,
           "gmacs_per_case": total_g, "ms_per_case": float(np.mean(times)), "ms_std": float(np.std(times)),
           "peak_mb": float(np.max(mems)), "n_cases": len(times),
           "split": args.split, "threads": torch.get_num_threads()}
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(args.out_dir, f"{args.name}.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
