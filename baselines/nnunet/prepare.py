"""Prepares a genuine nnU-Net v2 baseline on exactly our split.

    python baselines/nnunet/prepare.py convert --work /data/nnunet_work --set data.root=/data/BraTS2023-GLI
    (run nnUNetv2_plan_and_preprocess, see README.md)
    python baselines/nnunet/prepare.py splits  --work /data/nnunet_work

convert: copies the 876 training and 188 validation cases to imagesTr/labelsTr and the 187 test cases to
         imagesTs/labelsTs, with channels in our order (T1c, T1n, FLAIR, T2w) and region-based labels.
splits:  writes splits_final.json so that fold 0 trains on our training set and validates on our validation set.
"""
import argparse
import json
import shutil
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from litels3d.config import add_config_args, from_args
from litels3d.io import find_file
from litels3d.splits import load_split

DATASET = "Dataset501_BraTSGLI"


def convert(cfg, work):
    split = load_split(cfg)
    raw = os.path.join(work, "nnUNet_raw", DATASET)
    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        os.makedirs(os.path.join(raw, sub), exist_ok=True)

    def copy(cid, img_dir, lab_dir):
        folder = os.path.join(cfg.data.root, cid)
        for ch, mod in enumerate(cfg.data.modalities):
            dst = os.path.join(raw, img_dir, f"{cid}_{ch:04d}.nii.gz")
            if not os.path.exists(dst):
                shutil.copyfile(find_file(folder, cfg.data.suffixes[mod]), dst)
        dst = os.path.join(raw, lab_dir, f"{cid}.nii.gz")
        if not os.path.exists(dst):
            shutil.copyfile(find_file(folder, cfg.data.label_suffix), dst)

    train_val = split["train"] + split["val"]
    for i, cid in enumerate(train_val):
        copy(cid, "imagesTr", "labelsTr")
        if (i + 1) % 100 == 0:
            print(f"[nnunet] {i + 1}/{len(train_val)} training cases copied")
    for cid in split["test"]:
        copy(cid, "imagesTs", "labelsTs")
    meta = {"channel_names": {str(i): m.upper() for i, m in enumerate(cfg.data.modalities)},
            "labels": {"background": 0, "whole_tumor": [1, 2, 3], "tumor_core": [1, 3], "enhancing_tumor": [3]},
            "regions_class_order": [1, 2, 3], "numTraining": len(train_val), "file_ending": ".nii.gz"}
    json.dump(meta, open(os.path.join(raw, "dataset.json"), "w"), indent=2)
    print(f"[nnunet] raw dataset ready: {raw}")


def splits(cfg, work):
    pre = os.path.join(work, "nnUNet_preprocessed", DATASET)
    if not os.path.isdir(pre):
        raise SystemExit(f"{pre} not found: run nnUNetv2_plan_and_preprocess first")
    split = load_split(cfg)
    json.dump([{"train": split["train"], "val": split["val"]}], open(os.path.join(pre, "splits_final.json"), "w"), indent=2)
    print(f"[nnunet] fold 0 = our split ({len(split['train'])} train / {len(split['val'])} val)")


def main():
    p = add_config_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("step", choices=["convert", "splits"])
    p.add_argument("--work", required=True, help="folder that holds nnUNet_raw, nnUNet_preprocessed, nnUNet_results")
    args = p.parse_args()
    {"convert": convert, "splits": splits}[args.step](from_args(args), args.work)


if __name__ == "__main__":
    main()
