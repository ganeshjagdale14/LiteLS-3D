"""Multiply-accumulates per case, counted as in the paper (litels3d/flops.py), with thop for reference.
No data and no GPU are needed.

The counter adds up Conv/ConvTranspose/Linear multiply-accumulates from forward hooks (a transposed convolution is
counted on its input voxels). thop gives larger values for DynUNet (about 4.5x) and nnU-Net (about 7.7x).
Attention matrix products (SwinUNETR) are counted by neither.

    python scripts/count_macs.py --nnunet-model <...3d_fullres folder>
Writes runs/cost/macs_table.json; the values of the paper are in results/cost/operations.csv.
"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from litels3d.config import add_config_args, from_args
from litels3d.flops import count_gmacs
from litels3d.models import build_localizer, segmenter_builder


def macs(net, x):
    return count_gmacs(net, x)


def thop_g(net, x):
    try:
        from thop import profile
        with torch.no_grad():
            return profile(copy.deepcopy(net).eval(), inputs=(x,), verbose=False)[0] / 1e9
    except Exception as e:
        return float("nan")


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--nnunet-model", default=None)
    p.add_argument("--nnunet-json", default="runs/cost/nnunet.json", help="for the measured patches per case")
    p.add_argument("--out", default="runs/cost/macs_table.json")
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = from_args(args)
    c = len(cfg.data.modalities)
    loc = build_localizer(cfg)
    xl = torch.randn(1, c, *cfg.localizer.input_size)
    loc_m, loc_t = macs(loc, xl), thop_g(loc, xl)
    passes = 4 if cfg.localizer.tta else 1
    res = {"localizer_per_pass": {"macs": loc_m, "thop": loc_t}, "localizer_passes": passes, "models": {}}
    xs = torch.randn(1, c, *cfg.segmenter.window)
    for name, arch, seeds in (("litels3d_1seed", "litels3d", 1), ("litels3d_ens3", "litels3d", 3),
                              ("segresnet", "segresnet", 1), ("dynunet", "dynunet", 1), ("swinunetr", "swinunetr", 1),
                              ("hdcnet", "hdcnet", 1), ("dmfnet", "dmfnet", 1)):
        try:
            net = segmenter_builder(arch, cfg)()
        except Exception as e:
            print(name, "skipped:", repr(e)[:100]); continue
        m, t = macs(net, xs), thop_g(net, xs)
        res["models"][name] = {"seg_per_window": m, "seg_thop": t, "per_case": m * seeds + loc_m * passes,
                               "per_case_thop": t * seeds + loc_t * passes}
        print(name, res["models"][name], flush=True)
    if args.nnunet_model:
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        pr = nnUNetPredictor(device=torch.device("cpu"), verbose=False, allow_tqdm=False)
        pr.initialize_from_trained_model_folder(args.nnunet_model, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
        patch = tuple(pr.configuration_manager.patch_size)
        xn = torch.randn(1, c, *patch)
        m, t = macs(pr.network, xn), thop_g(pr.network, xn)
        n = json.load(open(args.nnunet_json))["patches_per_case"] if os.path.exists(args.nnunet_json) else 7.8
        res["models"]["nnunet"] = {"patch": list(patch), "per_patch": m, "per_patch_thop": t, "patches_per_case": n,
                                   "per_case_no_mirror": m * n, "per_case_mirror8": m * n * 8,
                                   "per_case_no_mirror_thop": t * n, "per_case_mirror8_thop": t * n * 8}
        print("nnunet", res["models"]["nnunet"], flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
