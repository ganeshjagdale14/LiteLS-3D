# LiteLS-3D: a lightweight localize-then-segment network for 3D glioma segmentation

This repository has the code for my paper on lightweight brain tumor
segmentation (submitted to IEEE Access, with Dr. Uttam M. Chaskar). It segments
the necrotic core, edema and enhancing tumor of adult gliomas in multi-parametric
MRI (T1n, T1c, T2w and FLAIR), using the BraTS 2023 adult glioma dataset.

Large 3D networks such as nnU-Net are accurate but need a lot of computation,
mainly because they slide a window over the whole scan. My idea was to find the
tumor first and then segment only that part of the scan:

1. A very small network (77K parameters) predicts a rough whole-tumor mask on a
   64 × 64 × 64 copy of the scan.
2. One 144 × 144 × 144 window is cut around this mask at full resolution.
3. A small 3D U-Net built from depthwise separable convolutions (1.05M parameters)
   segments this window in a single pass, so no sliding window is needed.

![Overview of LiteLS-3D](docs/fig1_framework.png)

## Results

Internal test set of BraTS 2023 adult glioma (187 held-out patients). All models
were trained and tested on the same split with the same metric code. LiteLS-3D
is the mean of three training runs; "× 3" is the ensemble of the three runs. Cost
is per patient on one NVIDIA RTX 5090.

| Method | Dice WT | Dice TC | Dice ET | Params (M) | GMACs | GPU time (ms) |
|---|---|---|---|---|---|---|
| SegResNet | 0.9263 | 0.9045 | 0.8396 | 4.78 | 216.5 | 168 |
| DynUNet | 0.9261 | 0.8964 | 0.8406 | 16.62 | 686.6 | 160 |
| SwinUNETR | 0.9288 | 0.8935 | 0.8370 | 15.78 | 370.8 | 231 |
| nnU-Net v2 (3d_fullres) | 0.9357 | 0.9106 | 0.8493 | 31.20 | 30,127 | 1,552 |
| nnU-Net v2, no mirroring | 0.9342 | 0.9092 | 0.8462 | 31.20 | 3,766 | 623 |
| **LiteLS-3D** | 0.9265 | 0.9020 | 0.8407 | **1.13** | **67.7** | **159** |
| LiteLS-3D × 3 | 0.9293 | 0.9070 | 0.8417 | 3.23 | 191.5 | 257 |

What I found:

- LiteLS-3D is within about one Dice point of nnU-Net in all three regions,
  with 28 times fewer parameters and about 450 times fewer operations.
- Its Dice is within 0.3 points of the MONAI baselines (SegResNet, DynUNet,
  SwinUNETR), while it is 4 to 15 times smaller.
- The paper also tests it on an external cohort from sub-Saharan Africa
  (BraTS-Africa) and with a missing MRI sequence; those per-patient results are
  in `results/`.

## Repository structure

```
litels3d/     the method: networks, localization, window, pipeline, losses, metrics
scripts/      split, training, prediction, evaluation, cost measurement
baselines/    MONAI baselines (SegResNet, DynUNet, SwinUNETR) and the nnU-Net v2 setup
analysis/     statistics and tables, from the per-patient files in results/
configs/      all settings used in the paper (litels3d.yaml)
splits/       the patient-level train / validation / test split
results/      per-patient results behind the tables
notebooks/    a short demo on one patient
tests/        small tests on synthetic data
docs/         figures and a step-by-step reproduction guide
```

## Setup

```bash
conda create -n litels3d python=3.11
conda activate litels3d
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the build for your GPU
pip install -e .
```

The data is not included. Download the BraTS 2023 adult glioma training data
from the organizers (Synapse) and give its folder with `--set data.root=...`
or in `configs/litels3d.yaml`.

## How to run

**Train** (one run of the segmentation network took about 19 h on one RTX 5090):

```bash
python scripts/build_localizer_cache.py --set data.root=/data/GLI
python scripts/train_localizer.py       --set data.root=/data/GLI
python scripts/train_segmenter.py       --set data.root=/data/GLI
```

**Segment and evaluate the test set:**

```bash
python scripts/predict.py  --split test --output preds/litels3d_seed0 \
    --localizer weights/litels3d_localizer.pt --segmenter weights/litels3d_segmenter_seed0.pt --set data.root=/data/GLI
python scripts/evaluate.py --split test --pred-dir preds/litels3d_seed0 --out results/check --set data.root=/data/GLI
```

The trained weights are in the [v1.0 release](https://github.com/ganeshjagdale14/LiteLS-3D/releases/tag/v1.0)
(see `weights/README.md`). `notebooks/demo.ipynb` segments one patient and shows the result.

**Rebuild the tables** from the per-patient results (no GPU needed):

```bash
python analysis/make_tables.py
```

The full list of steps for every table and figure of the paper is in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Notes

- The experiments in the paper were run with my development code. This
  repository is a cleaned version of it with the same final pipeline, and the
  trained weights load into it unchanged.
- The lesion-wise metric is my own implementation of the BraTS 2023 rules, not
  the organizers' script.
- The BraTS data and models trained on it are for research use only.

## Acknowledgements

This work was done at the Department of Instrumentation and Control
Engineering, COEP Technological University, Pune, under the supervision of
Dr. Uttam M. Chaskar. The baselines use [MONAI](https://github.com/Project-MONAI/MONAI)
and [nnU-Net](https://github.com/MIC-DKFZ/nnUNet). Data: BraTS 2023 adult glioma
(Menze et al., 2015; Bakas et al., 2017; Baid et al., 2021) and BraTS-Africa
(Adewole et al., 2026).

## Contact

Ganesh Jagdale · jagdalegt25.instru@coeptech.ac.in
