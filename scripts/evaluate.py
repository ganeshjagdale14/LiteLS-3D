"""Scores a folder of predictions against the ground truth, with the metrics of the paper (Section III-I).

    python scripts/evaluate.py --pred-dir preds/internal_test/litels3d_seed0 --split test \
                               --out results/internal_test/litels3d_seed0

    # nnU-Net's region-based output uses another label coding: remap it
    python scripts/evaluate.py --pred-dir /nnunet/predictions_test --split test --label-map nnunet \
                               --out results/internal_test/nnunet

    # an external cohort (case folders with labels under --gt-root)
    python scripts/evaluate.py --pred-dir preds/brats_africa/litels3d_seed0 --gt-root /data/BraTS-Africa \
                               --out results/brats_africa/litels3d_seed0

Writes voxel.csv (Dice, HD95, Jaccard, sensitivity, specificity per region and case) and summary.json. The voxel-wise
scores use the raw prediction. The lesion-wise scores of the paper come from the official BraTS 2023 code
(scripts/official_lesionwise.py). With --variants none cc50 cc100 cc200 cc500 wt200_tc100_et50 and --split val, this
script also gives lesion-wise scores from litels3d/lesionwise.py for several clean-up sizes (lesionwise_own_<variant>.csv),
which were used to choose the size on the validation set.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from litels3d.config import add_config_args, from_args
from litels3d.io import find_cases, load_label, load_prediction
from litels3d.lesionwise import CLEANUP_VARIANTS, lesionwise_metrics
from litels3d.metrics import REGIONS, voxel_metrics
from litels3d.splits import load_split
from litels3d.stats import write_rows

LABEL_MAPS = {"nnunet": [0, 2, 1, 3]}      # nnU-Net region output: 1 edema, 2 necrotic core -> BraTS coding


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--pred-dir", required=True)
    gt = p.add_mutually_exclusive_group(required=True)
    gt.add_argument("--split", choices=["train", "val", "test"])
    gt.add_argument("--gt-root")
    p.add_argument("--out", required=True)
    p.add_argument("--label-map", choices=list(LABEL_MAPS), default=None)
    p.add_argument("--variants", nargs="+", default=[], choices=list(CLEANUP_VARIANTS))
    args = p.parse_args()
    cfg = from_args(args)
    ev = cfg.evaluation
    lw_kw = dict(dilation=ev.lesionwise_dilation, min_lesion=ev.lesionwise_min_lesion_voxels, miss_hd95=ev.lesionwise_miss_hd95)

    if args.split:
        cases = {cid: os.path.join(cfg.data.root, cid) for cid in load_split(cfg)[args.split]}
    else:
        cases = find_cases(args.gt_root, cfg)
    label_map = LABEL_MAPS.get(args.label_map)
    voxel, lw = [], {v: [] for v in args.variants}
    for i, (cid, folder) in enumerate(cases.items()):
        pred_path = os.path.join(args.pred_dir, f"{cid}.nii.gz")
        if not os.path.exists(pred_path):
            print(f"[evaluate] missing prediction for {cid}, skipped")
            continue
        label, pred = load_label(folder, cfg), load_prediction(pred_path, label_map)
        assert pred.shape == label.shape, f"{cid}: prediction {pred.shape} vs label {label.shape}"
        voxel.append({"patient_id": cid, **voxel_metrics(pred, label)})
        for v in args.variants:
            lw[v].append({"patient_id": cid, **lesionwise_metrics(pred, label, v, **lw_kw)})
        if (i + 1) % 20 == 0 or i + 1 == len(cases):
            print(f"[evaluate] {i + 1}/{len(cases)}")
    if not voxel:
        raise SystemExit("no predictions found")

    os.makedirs(args.out, exist_ok=True)
    write_rows(voxel, os.path.join(args.out, "voxel.csv"))
    for v, rows in lw.items():
        write_rows(rows, os.path.join(args.out, f"lesionwise_own_{v}.csv"))
    mean = lambda rows, k: float(np.nanmean([float(r[k]) for r in rows]))
    summary = {"n_cases": len(voxel),
               "voxel": {f"{r}_{m}": mean(voxel, f"{r}_{m}") for r in REGIONS for m in ("dice", "hd95")},
               **{f"lesionwise_{v}": {f"{r}_{m}": mean(rows, f"{r}_{m}") for r in REGIONS for m in ("dice", "hd95")}
                  for v, rows in lw.items()}}
    summary["voxel"]["mean_dice"] = float(np.mean([summary["voxel"][f"{r}_dice"] for r in REGIONS]))
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)

    print(f"\n{str(len(voxel)) + ' cases':<28}{'WT':>8}{'TC':>8}{'ET':>8}")
    s = summary["voxel"]
    print(f"{'Dice':<28}" + "".join(f"{s[f'{r}_dice']:>8.4f}" for r in REGIONS) + f"   mean {s['mean_dice']:.4f}")
    print(f"{'HD95 (mm)':<28}" + "".join(f"{s[f'{r}_hd95']:>8.2f}" for r in REGIONS))
    for v in args.variants:
        s = summary[f"lesionwise_{v}"]
        print(f"{'lesion-wise Dice, ' + v:<28}" + "".join(f"{s[f'{r}_dice']:>8.4f}" for r in REGIONS))
    print(f"[evaluate] saved in {args.out}")


if __name__ == "__main__":
    main()
