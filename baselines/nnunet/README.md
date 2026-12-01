# nnU-Net v2 baseline

A genuine nnU-Net v2 `3d_fullres` model, trained with the framework's own pipeline on exactly our split:
fold 0 trains on our 876 training cases and validates on our 188 validation cases; the 187 test cases are
never seen. Region-based training (WT, TC, ET) as recommended for BraTS. 1,000 epochs, 31.2M parameters.

Set the three nnU-Net folders first (a path without spaces is safer):

```bash
export nnUNet_raw=/data/nnunet_work/nnUNet_raw
export nnUNet_preprocessed=/data/nnunet_work/nnUNet_preprocessed
export nnUNet_results=/data/nnunet_work/nnUNet_results
# Windows PowerShell: $env:nnUNet_raw = "D:\data\nnunet_work\nnUNet_raw"  (and the other two)
```

```bash
python baselines/nnunet/prepare.py convert --work /data/nnunet_work --set data.root=/data/BraTS2023-GLI
nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres --verify_dataset_integrity
python baselines/nnunet/prepare.py splits --work /data/nnunet_work
nnUNetv2_train 501 3d_fullres 0

# test set, default settings (sliding window, step 0.5, Gaussian weighting, mirroring)
nnUNetv2_predict -i $nnUNet_raw/Dataset501_BraTSGLI/imagesTs -o preds/internal_test/nnunet -d 501 -c 3d_fullres -f 0
# the same without mirroring
nnUNetv2_predict -i $nnUNet_raw/Dataset501_BraTSGLI/imagesTs -o preds/internal_test/nnunet_nomirror -d 501 -c 3d_fullres -f 0 --disable_tta

# scoring with our metrics (nnU-Net's region output uses another label coding)
python scripts/evaluate.py --pred-dir preds/internal_test/nnunet --split test --label-map nnunet --out results/internal_test/nnunet
```

Missing sequences and external cohorts: `baselines/nnunet/predict.py` (one sequence can be set to zero).
Cost per case: `baselines/nnunet/profile_nnunet.py`.

On Windows, if `nnUNetv2_*` commands pick up a different Python environment, call the entry points through the
interpreter of your environment, for example
`python -c "from nnunetv2.run.run_training import run_training_entry; run_training_entry()" 501 3d_fullres 0`.
