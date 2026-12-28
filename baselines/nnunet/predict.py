"""Runs the trained nnU-Net (fold 0) through its own predictor, optionally with one sequence removed.

    python baselines/nnunet/predict.py --model /data/nnunet_work/nnUNet_results/Dataset501_BraTSGLI/nnUNetTrainer__nnUNetPlans__3d_fullres \
        --split test --output preds/missing_sequence/nnunet/t1c --drop t1c --set data.root=/data/BraTS2023-GLI

For the normal test set you can equally use nnUNetv2_predict (README.md). Predictions are written in
nnU-Net's label coding; evaluate them with scripts/evaluate.py --label-map nnunet.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from litels3d.config import add_config_args, from_args
from litels3d.io import find_cases, find_file
from litels3d.splits import load_split


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--model", required=True, help="nnUNetTrainer__nnUNetPlans__3d_fullres folder")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--split", choices=["train", "val", "test"])
    src.add_argument("--input")
    p.add_argument("--output", required=True)
    p.add_argument("--drop", choices=["t1c", "t1n", "t2f", "t2w"], default=None)
    p.add_argument("--no-mirroring", action="store_true")
    args = p.parse_args()
    cfg = from_args(args)

    import torch
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    cases = ({cid: os.path.join(cfg.data.root, cid) for cid in load_split(cfg)[args.split]} if args.split
             else find_cases(args.input, cfg))
    pr = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=not args.no_mirroring,
                         perform_everything_on_device=True, device=torch.device("cuda"), verbose=False, allow_tqdm=False)
    pr.initialize_from_trained_model_folder(args.model, use_folds=(0,), checkpoint_name="checkpoint_final.pth")
    io = SimpleITKIO()
    drop = cfg.data.modalities.index(args.drop) if args.drop else None
    os.makedirs(args.output, exist_ok=True)
    for i, (cid, folder) in enumerate(cases.items()):
        files = [find_file(folder, cfg.data.suffixes[m]) for m in cfg.data.modalities]
        img, props = io.read_images(files)
        if drop is not None:
            img[drop] = 0
        seg = np.asarray(pr.predict_single_npy_array(img, props, None, None, False)).astype(np.uint8)
        io.write_seg(seg, os.path.join(args.output, f"{cid}.nii.gz"), props)
        if (i + 1) % 10 == 0 or i + 1 == len(cases):
            print(f"[nnunet] {i + 1}/{len(cases)}")


if __name__ == "__main__":
    main()
