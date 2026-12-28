**Table 2.** Internal test set (187 cases), voxel-wise. LiteLS-3D: mean ± s.d. over three runs.
| Method | Dice WT | Dice TC | Dice ET | Dice mean | HD95 WT | HD95 TC | HD95 ET |
|---|---|---|---|---|---|---|---|
| HDC-Net | 0.9209 | 0.8957 | 0.8263 | 0.8810 | 5.50 | 4.26 | 3.98 |
| DMFNet | 0.9222 | 0.9013 | 0.8329 | 0.8855 | 5.60 | 3.61 | 3.59 |
| SegResNet | 0.9263 | 0.9045 | 0.8396 | 0.8901 | 4.83 | 3.69 | 3.82 |
| DynUNet | 0.9261 | 0.8964 | 0.8406 | 0.8877 | 4.77 | 4.23 | 3.85 |
| SwinUNETR | 0.9288 | 0.8935 | 0.8370 | 0.8864 | 4.62 | 4.76 | 4.74 |
| nnU-Net v2 | 0.9357 | 0.9106 | 0.8493 | 0.8985 | 3.87 | 3.59 | 3.63 |
| nnU-Net v2 w/o TTA | 0.9342 | 0.9092 | 0.8462 | 0.8965 | 4.04 | 3.67 | 3.65 |
| LiteLS-3D (proposed) | 0.9265 ± 0.0024 | 0.9020 ± 0.0019 | 0.8407 ± 0.0028 | 0.8898 ± 0.0023 | 4.96 | 4.05 | 3.76 |
| LiteLS-3D x 3 (proposed) | 0.9293 | 0.9070 | 0.8417 | 0.8926 | 4.79 | 3.82 | 3.48 |

**Table 3.** Internal test set, lesion-wise Dice and HD95 (mm) from the official BraTS 2023 code, after removing components < 200 voxels.
| Method | Dice WT | Dice TC | Dice ET | HD95 WT | HD95 TC | HD95 ET |
|---|---|---|---|---|---|---|
| nnU-Net v2 | 0.8811 | 0.8774 | 0.8367 | 23.67 | 22.81 | 27.50 |
| nnU-Net v2 w/o TTA | 0.8835 | 0.8772 | 0.8280 | 22.30 | 24.07 | 32.73 |
| LiteLS-3D (proposed) | 0.8759 | 0.8664 | 0.8123 | 24.66 | 24.80 | 34.53 |
| LiteLS-3D x 3 (proposed) | 0.8844 | 0.8721 | 0.8211 | 21.38 | 23.85 | 31.55 |

**Table 4.** Cost per case (batch size 1, reading from disk excluded). RTX 5090: mean of two runs over 20 validation cases, higher peak memory of the two; T1000: 20 cases; CPU: Core i7-14700T, 20 threads, 5 cases.
| Method | Params (M) | GMACs | RTX 5090 (ms) | Memory (MB) | T1000 (s) | CPU (s) | Dice mean |
|---|---|---|---|---|---|---|---|
| HDC-Net | 0.37 | 31.8 | 114 | 894 | 0.34 | 2.01 | 0.8810 |
| DMFNet | 3.95 | 43.3 | 121 | 1,059 | 0.48 | 2.49 | 0.8855 |
| SegResNet | 4.78 | 216.5 | 136 | 1,174 | 1.08 | 2.78 | 0.8901 |
| DynUNet | 16.62 | 686.6 | 121 | 1,715 | 2.63 | 5.11 | 0.8877 |
| SwinUNETR | 15.78 | 370.8 | 196 | 6,222 | 4.61 | 11.36 | 0.8864 |
| nnU-Net v2 | 31.20 | 30,127 | 1,330 | 1,408 | 109.15 | - | 0.8985 |
| nnU-Net v2 w/o TTA | 31.20 | 3,766 | 446 | 1,364 | 14.06 | - | 0.8965 |
| Whole-volume control | 1.05 | 1,114.7 | 492 | 1,903 | 7.65 | 68.63 | 0.8979 |
| LiteLS-3D (proposed) | 1.13 | 67.7 | 123 | 1,821 | 0.58 | 4.51 | 0.8898 |
| LiteLS-3D x 3 (proposed) | 3.23 | 191.5 | 168 | 1,924 | 1.39 | 10.36 | 0.8926 |

**Table 5.** LiteLS-3D minus nnU-Net v2 on the internal test set (Dice points). NI: non-inferior at the margin.
| Method | Metric | Region | Mean difference | 95% CI | NI (1 point) | NI (2 points) | Single runs NI (2 points) |
|---|---|---|---|---|---|---|---|
| LiteLS-3D (proposed) | Voxel-wise Dice | WT | -0.92 | [-1.49, -0.44] | no | yes | 3/3 |
| LiteLS-3D (proposed) | Voxel-wise Dice | TC | -0.86 | [-1.39, -0.31] | no | yes | 3/3 |
| LiteLS-3D (proposed) | Voxel-wise Dice | ET | -0.85 | [-1.72, +0.04] | no | yes | 2/3 |
| LiteLS-3D (proposed) | Lesion-wise Dice | WT | -0.52 | [-2.51, +1.45] | no | no | 0/3 |
| LiteLS-3D (proposed) | Lesion-wise Dice | TC | -1.10 | [-1.79, -0.45] | no | yes | 1/3 |
| LiteLS-3D (proposed) | Lesion-wise Dice | ET | -2.44 | [-4.05, -1.15] | no | no | 0/3 |
| LiteLS-3D x 3 (proposed) | Voxel-wise Dice | WT | -0.64 | [-1.24, -0.12] | no | yes | - |
| LiteLS-3D x 3 (proposed) | Voxel-wise Dice | TC | -0.36 | [-0.88, +0.22] | yes | yes | - |
| LiteLS-3D x 3 (proposed) | Voxel-wise Dice | ET | -0.76 | [-1.47, -0.01] | no | yes | - |
| LiteLS-3D x 3 (proposed) | Lesion-wise Dice | WT | +0.33 | [-1.83, +2.45] | no | yes | - |
| LiteLS-3D x 3 (proposed) | Lesion-wise Dice | TC | -0.53 | [-1.27, +0.15] | no | yes | - |
| LiteLS-3D x 3 (proposed) | Lesion-wise Dice | ET | -1.56 | [-3.07, -0.40] | no | no | - |

**Table 6.** Design steps on the validation set (188 cases, one training run per step). Change in Dice points with respect to the previous step; *: the 95% confidence interval excludes zero.
| Step | Configuration | Params (M) | Dice WT | Dice TC | Dice ET | Change (WT / TC / ET) |
|---|---|---|---|---|---|---|
| 1 | 3D U-Net, whole volume resized to 128^3 | 15.36 | 0.8529 | 0.8137 | 0.6846 | - |
| 2 | + tumor crop (box regression, resized to 128^3) | 15.42 | 0.8714 | 0.8488 | 0.7301 | +1.84* / +3.52* / +4.55* |
| 3 | + depthwise separable convolution | 1.11 | 0.8781 | 0.8457 | 0.7369 | +0.67* / -0.32 / +0.68 |
| 4 | + data augmentation | 1.11 | 0.8946 | 0.8684 | 0.7801 | +1.65* / +2.27* / +4.32* |
| 5a | + mask localization (crop resized to 128^3) | 1.13 | 0.9072 | 0.8738 | 0.7744 | +1.26* / +0.54* / -0.57 |
| 5b | + native 144^3 window (LiteLS-3D) | 1.13 | 0.9337 | 0.9133 | 0.8568 | +2.64* / +3.95* / +8.24* |

**Table 7.** Settings of the localization stage on the validation set (188 cases, run 1), one setting changed at a time. Enlarged: windows larger than 144^3. Outside: cases with tumor outside the window (more than 1% of it).
| Setting | Dice WT | Dice TC | Dice ET | Change [95% CI] | Enlarged | Outside |
|---|---|---|---|---|---|---|
| Default (tau 0.4, rho 0.18, component rule, 4 flips) | 0.9337 | 0.9133 | 0.8568 | - | 15 | 6 (2) |
| tau 0.2 | 0.9325 | 0.9130 | 0.8555 | -0.09 [-0.20, -0.01] | 19 | 6 (1) |
| tau 0.3 | 0.9335 | 0.9132 | 0.8564 | -0.03 [-0.07, +0.00] | 16 | 6 (2) |
| tau 0.5 | 0.9338 | 0.9141 | 0.8581 | +0.07 [-0.01, +0.18] | 13 | 6 (2) |
| tau 0.6 | 0.9340 | 0.9143 | 0.8579 | +0.08 [-0.00, +0.20] | 12 | 6 (2) |
| rho 0.1 | 0.9347 | 0.9147 | 0.8598 | +0.18 [+0.07, +0.30] | 6 | 7 (2) |
| rho 0.25 | 0.9307 | 0.9099 | 0.8494 | -0.46 [-0.67, -0.27] | 41 | 6 (2) |
| rho 0.35 | 0.9261 | 0.9034 | 0.8369 | -1.25 [-1.53, -0.98] | 78 | 4 (2) |
| All components kept | 0.9329 | 0.9126 | 0.8550 | -0.11 [-0.25, -0.01] | 18 | 5 (0) |
| Largest component only | 0.9339 | 0.9121 | 0.8564 | -0.05 [-0.22, +0.09] | 13 | 10 (5) |
| No flipping (K = 1) | 0.9336 | 0.9131 | 0.8562 | -0.03 [-0.11, +0.04] | 16 | 6 (1) |
| Ground-truth box | 0.9337 | 0.9126 | 0.8537 | -0.13 [-0.32, +0.08] | 25 | 0 (0) |

**Table 8.** BraTS-Africa (95 cases) without retraining. Drop: change of the mean Dice from the internal test set (points).
| Method | Dice WT | Dice TC | Dice ET | Dice mean | Drop |
|---|---|---|---|---|---|
| SegResNet | 0.915 | 0.844 | 0.805 | 0.8544 | -3.6 |
| DynUNet | 0.910 | 0.817 | 0.789 | 0.8387 | -4.9 |
| SwinUNETR | 0.903 | 0.804 | 0.785 | 0.8308 | -5.6 |
| nnU-Net v2 | 0.922 | 0.835 | 0.807 | 0.8546 | -4.4 |
| LiteLS-3D (proposed) | 0.913 | 0.823 | 0.788 | 0.8415 ± 0.0045 | -4.8 |
| LiteLS-3D x 3 (proposed) | 0.918 | 0.830 | 0.794 | 0.8473 | -4.5 |

**Table 9.** Change of the mean Dice (points) when one sequence is set to zero at test time (187 cases). Difference: change of LiteLS-3D (mean of the runs) minus change of nnU-Net; positive means that LiteLS-3D loses less.
| Missing | Run 1 | Run 2 | Run 3 | Mean | x 3 | nnU-Net | Difference | 95% CI |
|---|---|---|---|---|---|---|---|---|
| T1c | -32.57 | -35.56 | -42.72 | -36.95 | -35.77 | -39.41 | +2.47 | [+0.66, +4.21] |
| T1n | -3.25 | -1.93 | -2.14 | -2.44 | -1.01 | -1.06 | -1.38 | [-2.02, -0.83] |
| FLAIR | -11.29 | -12.06 | -12.00 | -11.79 | -10.63 | -12.51 | +0.72 | [-1.19, +2.64] |
| T2w | -2.54 | -2.56 | -2.08 | -2.40 | -1.93 | -3.35 | +0.96 | [-0.21, +2.14] |

