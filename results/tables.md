**Table II.** Internal test set, voxel-wise. LiteLS-3D: mean ± s.d. over three runs.
| Method | Dice WT | Dice TC | Dice ET | Dice mean | HD95 WT | HD95 TC | HD95 ET |
|---|---|---|---|---|---|---|---|
| SegResNet | 0.9263 | 0.9045 | 0.8396 | 0.8901 | 4.83 | 3.69 | 3.82 |
| DynUNet | 0.9261 | 0.8964 | 0.8406 | 0.8877 | 4.77 | 4.23 | 3.85 |
| SwinUNETR | 0.9288 | 0.8935 | 0.8370 | 0.8864 | 4.62 | 4.76 | 4.74 |
| nnU-Net v2 | 0.9357 | 0.9106 | 0.8493 | 0.8985 | 3.87 | 3.59 | 3.63 |
| nnU-Net v2 w/o TTA | 0.9342 | 0.9092 | 0.8462 | 0.8965 | 4.04 | 3.67 | 3.65 |
| LiteLS-3D (proposed) | 0.9265 ± 0.0024 | 0.9020 ± 0.0019 | 0.8407 ± 0.0028 | 0.8898 ± 0.0023 | 4.96 | 4.05 | 3.76 |
| LiteLS-3D x 3 (proposed) | 0.9293 | 0.9070 | 0.8417 | 0.8926 | 4.79 | 3.82 | 3.48 |

**Table III.** Internal test set, lesion-wise Dice after removing components < 200 voxels.
| Method | WT | TC | ET |
|---|---|---|---|
| nnU-Net v2 | 0.881 | 0.877 | 0.837 |
| nnU-Net v2 w/o TTA | 0.886 | 0.877 | 0.828 |
| LiteLS-3D (proposed) | 0.877 | 0.867 | 0.813 |
| LiteLS-3D x 3 (proposed) | 0.887 | 0.872 | 0.821 |

**Table IV.** Cost per case on the GPU (batch 1, mixed precision, mean over the timed validation cases, reading from disk excluded).
| Method | Params (M) | GMACs | Time (ms) | Mem (MB) | Dice mean |
|---|---|---|---|---|---|
| SegResNet | 4.78 | 216.5 | 168 | 1,122 | 0.8901 |
| DynUNet | 16.62 | 686.6 | 160 | 1,661 | 0.8877 |
| SwinUNETR | 15.78 | 370.8 | 231 | 6,203 | 0.8864 |
| nnU-Net v2 | 31.20 | 30,127 | 1,552 | 1,499 | 0.8985 |
| nnU-Net v2 w/o TTA | 31.20 | 3,766 | 623 | 1,452 | 0.8965 |
| LiteLS-3D (proposed) | 1.13 | 67.7 | 159 | 1,769 | 0.8898 |
| LiteLS-3D x 3 (proposed) | 3.23 | 191.5 | 257 | 1,872 | 0.8926 |

**Table VII.** BraTS-Africa without retraining. Drop: change of the mean Dice from the internal test set (points).
| Method | Dice WT | Dice TC | Dice ET | Dice mean | Drop |
|---|---|---|---|---|---|
| SegResNet | 0.915 | 0.844 | 0.805 | 0.8544 | -3.6 |
| DynUNet | 0.910 | 0.817 | 0.789 | 0.8387 | -4.9 |
| SwinUNETR | 0.903 | 0.804 | 0.785 | 0.8308 | -5.6 |
| nnU-Net v2 | 0.922 | 0.835 | 0.807 | 0.8546 | -4.4 |
| LiteLS-3D (proposed) | 0.913 | 0.823 | 0.788 | 0.8415 ± 0.0045 | -4.8 |
| LiteLS-3D x 3 (proposed) | 0.918 | 0.830 | 0.794 | 0.8473 | -4.5 |

**Table VIII.** One sequence set to zero at test time (internal test set; LiteLS-3D: run 1). Loss in mean-Dice points.
| Missing | LiteLS-3D WT | LiteLS-3D TC | LiteLS-3D ET | LiteLS-3D loss | nnU-Net WT | nnU-Net TC | nnU-Net ET | nnU-Net loss |
|---|---|---|---|---|---|---|---|---|
| none | 0.929 | 0.904 | 0.844 | - | 0.936 | 0.911 | 0.849 | - |
| t1c | 0.888 | 0.533 | 0.280 | -32.6 | 0.901 | 0.471 | 0.141 | -39.4 |
| t1n | 0.892 | 0.878 | 0.810 | -3.3 | 0.925 | 0.898 | 0.841 | -1.1 |
| t2f | 0.705 | 0.835 | 0.798 | -11.3 | 0.642 | 0.864 | 0.814 | -12.5 |
| t2w | 0.896 | 0.885 | 0.820 | -2.5 | 0.876 | 0.877 | 0.842 | -3.4 |

