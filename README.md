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

Internal test set of BraTS 2023 adult glioma (187 held-out patients). All networks
were trained and tested on the same split and scored with the same metric code.
LiteLS-3D is the mean of three training runs; "× 3" is the ensemble of the three
runs. Cost is per patient.

| Method | Dice WT | Dice TC | Dice ET | Params (M) | GMACs | RTX 5090 (ms) | T1000 8 GB (s) |
|---|---|---|---|---|---|---|---|
| HDC-Net | 0.9209 | 0.8957 | 0.8263 | 0.37 | 31.8 | 114 | 0.34 |
| DMFNet | 0.9222 | 0.9013 | 0.8329 | 3.95 | 43.3 | 121 | 0.48 |
| SegResNet | 0.9263 | 0.9045 | 0.8396 | 4.78 | 216.5 | 136 | 1.08 |
| DynUNet | 0.9261 | 0.8964 | 0.8406 | 16.62 | 686.6 | 121 | 2.63 |
| SwinUNETR | 0.9288 | 0.8935 | 0.8370 | 15.78 | 370.8 | 196 | 4.61 |
| nnU-Net v2 (3d_fullres) | 0.9357 | 0.9106 | 0.8493 | 31.20 | 30,127 | 1,330 | 109.15 |
| nnU-Net v2, no mirroring | 0.9342 | 0.9092 | 0.8462 | 31.20 | 3,766 | 446 | 14.06 |
| Whole-volume control | 0.9329 | 0.9030 | 0.8579 | 1.05 | 1,114.7 | 492 | 7.65 |
| **LiteLS-3D** | 0.9265 | 0.9020 | 0.8407 | 1.13 | 67.7 | 123 | 0.58 |
| LiteLS-3D × 3 | 0.9293 | 0.9070 | 0.8417 | 3.23 | 191.5 | 168 | 1.39 |

HDC-Net, DMFNet, SegResNet, DynUNet and SwinUNETR run inside my pipeline, with the
same localization network and window. The whole-volume control is my segmentation
network without the localization step, applied with a sliding window.

What I found:

- Compared with nnU-Net without mirroring, LiteLS-3D needs 56 times fewer
  operations and is 3.6 times faster on an RTX 5090 and 24 times faster on an 8 GB
  T1000. Its voxel-wise Dice stays within one point of nnU-Net on average.
- The localization step makes the same small network 4 times faster on the RTX 5090
  and 13 times faster on the T1000, for 0.8 points of mean Dice.
- For the lesion-wise Dice (official BraTS 2023 code), LiteLS-3D is close to
  nnU-Net for the whole tumor and the tumor core; the enhancing tumor is where
  nnU-Net keeps its largest lead.

The paper also has an ablation study, the sensitivity to the localization settings,
an external test on BraTS-Africa and a test with one missing sequence. The
per-patient results of all of them are in `results/`.

## Repository structure

```
litels3d/     the method: networks, localization, window, pipeline, losses, metrics
scripts/      split, training, prediction, evaluation, cost measurement
baselines/    HDC-Net, DMFNet, SegResNet, DynUNet, SwinUNETR and the nnU-Net v2 setup
analysis/     statistics and tables, from the per-patient files in results/
configs/      all settings used in the paper (litels3d.yaml)
splits/       the patient-level train / validation / test split
results/      per-patient results, cost measurements and the tables of the paper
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
pip install -e ".[baselines]"                                          # only for the MONAI networks and nnU-Net
```

The data is not included. Download the BraTS 2023 adult glioma training data
from the organizers (Synapse) and give its folder with `--set data.root=...`
or in `configs/litels3d.yaml`.

## How to run

**Train** (about 0.6 h for the localization network and 19 h for one run of the
segmentation network on one RTX 5090):

```bash
python scripts/build_localizer_cache.py --set data.root=/data/GLI
python scripts/train_localizer.py       --set data.root=/data/GLI
python scripts/train_segmenter.py       --set data.root=/data/GLI
```

**Segment and evaluate the test set:**

```bash
python scripts/predict.py  --split test --output preds/litels3d_seed0 \
    --localizer weights/litels3d_localizer.pt --segmenter weights/litels3d_segmenter_seed0.pt --set data.root=/data/GLI
python scripts/evaluate.py --split test --pred-dir preds/litels3d_seed0 --out runs/check --set data.root=/data/GLI
```

The trained weights are in the [v1.0 release](https://github.com/ganeshjagdale14/LiteLS-3D/releases/tag/v1.0)
(see `weights/README.md`). `notebooks/demo.ipynb` segments one patient and shows the result.

**Rebuild the tables** of the paper from the per-patient results (no GPU needed):

```bash
python analysis/make_tables.py          # writes results/tables.md
```

The full list of steps for every table of the paper is in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Notes

- The experiments in the paper were run with my development code. This
  repository is a cleaned version of it with the same final pipeline, and the
  trained weights load into it unchanged.
- The BraTS data and models trained on it are for research use only.
- My code is under the MIT license. `baselines/lightweight_models.py` contains the
  code of the authors of HDC-Net and DMFNet under the Apache License 2.0
  (`baselines/LICENSE-APACHE-2.0`); the few changed lines are marked in the file.

## Acknowledgements

This work was done at the Department of Instrumentation and Control
Engineering, COEP Technological University, Pune, under the supervision of
Dr. Uttam M. Chaskar. The baselines use [MONAI](https://github.com/Project-MONAI/MONAI),
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet),
[HDC-Net](https://github.com/luozhengrong/HDC-Net) and
[DMFNet](https://github.com/China-LiuXiaopeng/BraTS-DMFNet). The lesion-wise scores
use the [BraTS 2023 evaluation code](https://github.com/rachitsaluja/BraTS-2023-Metrics).
Data: BraTS 2023 adult glioma (Menze et al., 2015; Bakas et al., 2017; Baid et al., 2021)
and BraTS-Africa (Adewole et al., 2026).

## Contact

Ganesh Jagdale · jagdalegt25.instru@coeptech.ac.in
