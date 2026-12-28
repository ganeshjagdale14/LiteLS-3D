# Per-case results

These are the per-case scores behind the tables of the paper (case identifiers are the public BraTS IDs).
`python analysis/make_tables.py` rebuilds Tables 2 to 9 from them (`tables.md`). Table 1 of the paper lists
published values.

Model names: `litels3d_seed0`, `litels3d_seed1` and `litels3d_seed2` are runs 1, 2 and 3 of LiteLS-3D,
`litels3d_ensemble` is LiteLS-3D × 3, `nnunet_nomirror` is nnU-Net without mirroring and `wholevolume` is the
segmentation network without the localization step.

| File | Content | Table |
|---|---|---|
| `internal_test/<model>/voxel.csv` | Dice, HD95, Jaccard, sensitivity and specificity per region, 187 test cases | 2, 4, 5 |
| `internal_test/<model>/lesionwise_<none or cc200>.csv` | lesion-wise Dice and HD95 from the official BraTS 2023 code, without clean-up and after removing components < 200 voxels; false-positive and missed lesions; voxel-wise values of the same code | 3, 5 |
| `internal_test/<model>/voxel_gtbox.csv` | the same network with the ground-truth box | - |
| `cost/operations.csv` | parameters and GMACs per pass and per case; thop values for comparison | 4 |
| `cost/timings.csv` | time per case and peak memory on the RTX 5090 (two runs), the T1000 and the CPU (20 and 4 threads) | 4 |
| `cost/training_time_rtx5090.csv` | training time per network. HDC-Net, DMFNet and the whole-volume control were trained in parallel with other jobs, so their times are not comparable and are not listed | - |
| `ablation/<val or test>/step<1 ... 5b>.csv` | the design steps, one training run per step; the paper reports the validation set (188 cases) | 6 |
| `localizer_settings/val_per_case.csv` | settings of the localization stage, 188 validation cases, run 1 | 7 |
| `brats_africa/<model>/voxel.csv` | the 95 BraTS-Africa cases, without retraining | 8 |
| `missing_sequence/<model>/<sequence>/voxel.csv` | one sequence set to zero at test time (`none`: complete input) | 9 |
| `missing_sequence/localizer_per_case.csv` | window size and tumor outside the window for each missing sequence | - |
| `missing_sequence/flair_box_test.csv` | missing FLAIR, with the window taken from the complete scan or from the scan without FLAIR | - |
