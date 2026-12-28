"""Lesion-wise Dice and HD95 with the official BraTS 2023 evaluation code (Section III-I, Tables 3 and 5).

The official code (https://github.com/rachitsaluja/BraTS-2023-Metrics) is used without changes, with its setting for
the adult glioma task ("BraTS-GLI"). It is not part of this repository and needs the old package versions listed in
its requirements.txt, so the work is done in two steps:

1. In the normal environment: remove the components below the clean-up size (cc200 = 200 voxels, chosen on the
   validation set) and write the predictions in the voxel order of the label files.

    python scripts/official_lesionwise.py prepare --split test --pred-dir preds/internal_test/litels3d_seed0 \
        --out preds/official/litels3d_seed0 --set data.root=/data/BraTS2023-GLI      # nnU-Net: add --label-map nnunet

2. In a second environment with the official requirements (Python 3.10):

    git clone https://github.com/rachitsaluja/BraTS-2023-Metrics
    conda create -n brats_official python=3.10 && conda activate brats_official
    pip install -r BraTS-2023-Metrics/requirements.txt
    python scripts/official_lesionwise.py score --official BraTS-2023-Metrics --pred-dir preds/official/litels3d_seed0 \
        --gt-root /data/BraTS2023-GLI --out results/internal_test/litels3d_seed0

Writes lesionwise_none.csv and lesionwise_cc200.csv, the files that analysis/ reads.
"""
import argparse
import csv
import glob
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor

REGIONS = ("WT", "TC", "ET")
COLUMNS = (("dice", "LesionWise_Score_Dice"), ("hd95", "LesionWise_Score_HD95"), ("false_pos", "Num_FP"),
           ("missed", "Num_FN"), ("voxel_dice", "Legacy_Dice"), ("voxel_hd95", "Legacy_HD95"))


# ------------------------------------------------------------------------------------------------------- 1) prepare
def prepare(argv):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import nibabel as nib
    import numpy as np
    from litels3d.config import add_config_args, from_args
    from litels3d.io import find_file, load_prediction
    from litels3d.lesionwise import CLEANUP_VARIANTS, remove_small_components
    from litels3d.splits import load_split

    p = add_config_args(argparse.ArgumentParser(prog="official_lesionwise.py prepare"))
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label-map", choices=["nnunet"], default=None)
    p.add_argument("--variants", nargs="+", default=["none", "cc200"], choices=list(CLEANUP_VARIANTS))
    args = p.parse_args(argv)
    cfg = from_args(args)
    ids = load_split(cfg)[args.split]
    for i, cid in enumerate(ids):
        gt = nib.load(find_file(os.path.join(cfg.data.root, cid), cfg.data.label_suffix))
        pred = load_prediction(os.path.join(args.pred_dir, f"{cid}.nii.gz"), [0, 2, 1, 3] if args.label_map else None)
        # the predictions are in RAS order; the official code compares voxel by voxel with the label file as stored
        to_file = nib.orientations.ornt_transform(nib.orientations.io_orientation(nib.as_closest_canonical(gt).affine),
                                                  nib.orientations.io_orientation(gt.affine))
        for v in args.variants:
            data = nib.orientations.apply_orientation(remove_small_components(pred, *CLEANUP_VARIANTS[v]), to_file)
            assert data.shape == gt.shape, f"{cid}: prediction {data.shape} vs label {gt.shape}"
            header = gt.header.copy()
            header.set_data_dtype(np.uint8)
            os.makedirs(os.path.join(args.out, v), exist_ok=True)
            nib.save(nib.Nifti1Image(np.ascontiguousarray(data).astype(np.uint8), gt.affine, header),
                     os.path.join(args.out, v, f"{cid}.nii.gz"))
        if (i + 1) % 25 == 0 or i + 1 == len(ids):
            print(f"[prepare] {i + 1}/{len(ids)}")


# --------------------------------------------------------------------------------------------------------- 2) score
_official = None


def _score_case(job):
    global _official
    folder, cid, pred, gt = job
    if _official is None:
        sys.path.append(folder)                                      # for the official 'import surface_distance'
        spec = importlib.util.spec_from_file_location("brats2023_metrics", os.path.join(folder, "metrics.py"))
        _official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_official)
    table = _official.get_LesionWiseResults(pred, gt, "BraTS-GLI")
    by_region = {r["Labels"]: r for _, r in table.iterrows()}
    row = {"patient_id": cid}
    for region in REGIONS:
        for name, key in COLUMNS:
            value = float(by_region[region][key])
            row[f"{region}_{name}"] = int(value) if name in ("false_pos", "missed") else value
    return row


def score(argv):
    p = argparse.ArgumentParser(prog="official_lesionwise.py score")
    p.add_argument("--official", required=True, help="folder of the official code (holds metrics.py)")
    p.add_argument("--pred-dir", required=True, help="output folder of the prepare step")
    p.add_argument("--gt-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 2)))
    args = p.parse_args(argv)
    folder = os.path.abspath(args.official)
    for v in sorted(os.listdir(args.pred_dir)):
        jobs = []
        for pred in sorted(glob.glob(os.path.join(args.pred_dir, v, "*.nii.gz"))):
            cid = os.path.basename(pred)[:-len(".nii.gz")]
            jobs.append((folder, cid, pred, os.path.join(args.gt_root, cid, f"{cid}-seg.nii.gz")))
        if not jobs:
            continue
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(_score_case, jobs, chunksize=2))
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"lesionwise_{v}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[score] {v}: {len(rows)} cases | lesion-wise Dice " + "  ".join(
            f"{r} {sum(x[f'{r}_dice'] for x in rows) / len(rows):.4f}" for r in REGIONS))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("prepare", "score"):
        print(__doc__)
        raise SystemExit("first argument: prepare or score")
    {"prepare": prepare, "score": score}[sys.argv[1]](sys.argv[2:])
