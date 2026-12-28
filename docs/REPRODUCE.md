# Reproducing the paper

There are two routes. Route A rebuilds the tables and statistics from the per-case results in `results/`, in a few
minutes and without a GPU. Route B re-runs the experiments from the raw data.

## Route A: from the per-case results

```bash
python analysis/make_tables.py            # Tables 2 to 9 -> results/tables.md
python analysis/noninferiority.py         # Table 5, LiteLS-3D (three runs averaged per case, and each run alone)
python analysis/noninferiority.py --ours litels3d_ensemble    # Table 5, LiteLS-3D x 3
python analysis/compare_models.py         # LiteLS-3D against every other network on the internal test set
python analysis/failure_analysis.py       # median differences, most difficult cases, ground-truth box
python analysis/external_stats.py         # BraTS-Africa comparisons
python analysis/missing_sequence_stats.py # missing sequences, effect on the localization, FLAIR box test
python analysis/plot_cost.py              # accuracy against cost, with the values of Tables 2 and 4 (as in Fig. 4)
```

## Route B: from the raw data

The commands assume `--set data.root=/data/GLI` (left out below) and the released weights in `weights/`.
Training times are for one RTX 5090.

| Paper item | Commands | Training time |
|---|---|---|
| Split | `scripts/make_split.py` checks the split of this repository against your data folder | - |
| Localization network | `scripts/build_localizer_cache.py`, then `scripts/train_localizer.py` (200 epochs) | 0.6 h |
| Segmentation network, three runs | `scripts/train_segmenter.py`, then with `--seed 1` and `--seed 2` (100 epochs) | 18.3 to 19.0 h each |
| SegResNet, DynUNet, SwinUNETR | `scripts/train_segmenter.py --arch segresnet` (`dynunet`, `swinunetr`) | 19.7, 18.6 and 24.5 h |
| HDC-Net, DMFNet | `scripts/train_segmenter.py --arch hdcnet` (`dmfnet`) | not measured alone |
| nnU-Net v2 | `baselines/nnunet/README.md` (1,000 epochs) | 7.2 h |
| Whole-volume control | `scripts/train_wholevolume.py`, `scripts/predict_wholevolume.py` | not measured alone |
| Table 2 | `scripts/predict.py --split test ...`, then `scripts/evaluate.py --split test ...` for each network | |
| Tables 3 and 5, lesion-wise | `scripts/official_lesionwise.py prepare`, then `score` with the official BraTS 2023 code | |
| Choice of the clean-up size | `scripts/evaluate.py --split val --variants none cc50 cc100 cc200 cc500 wt200_tc100_et50` | |
| Table 4 | `scripts/count_macs.py`, `scripts/profile_cost.py`, `scripts/profile_wholevolume.py`, `baselines/nnunet/profile_nnunet.py` | |
| Table 7 | `scripts/localizer_settings.py --split val ...` | |
| Table 8 | `scripts/predict.py --input /data/BraTS-Africa ...`, `scripts/evaluate.py --gt-root /data/BraTS-Africa ...` | |
| Table 9 | `scripts/predict.py --split test --drop t1c ...` (and `t1n`, `t2f`, `t2w`); nnU-Net: `baselines/nnunet/predict.py --drop ...` | |
| Missing FLAIR, window from the complete scan | `scripts/predict.py --split test --drop t2f --box-from-complete ...` | |

Write each evaluation to the folder that `analysis/` reads (see `results/README.md`), for example

```bash
python scripts/predict.py  --split test --output preds/internal_test/litels3d_seed1 \
       --localizer weights/litels3d_localizer.pt --segmenter weights/litels3d_segmenter_seed1.pt
python scripts/evaluate.py --split test --pred-dir preds/internal_test/litels3d_seed1 \
       --out results/internal_test/litels3d_seed1
```

## Notes

* Ablation (Table 6): this repository contains the final pipeline (step 5b). For the earlier steps 1 to 5a, the
  per-case results are given in `results/ablation/`.
* Re-training gives networks that differ slightly from the released ones, because GPU training is not fully
  deterministic and run 1 was trained without a fixed seed. The three runs differ by at most 0.44 points of mean Dice.
* Precision: the scores of LiteLS-3D and of the whole-volume control on the internal test set were computed in 32-bit
  floating point (`inference.amp: false`, the default). The scores of the other networks, and all scores on BraTS-Africa
  and with a missing sequence, were computed in mixed precision; add `--amp` to `scripts/predict.py` for these. With
  mixed precision, the Dice of LiteLS-3D changed by at most 0.0017 in any test case.
* GMACs are counted with forward hooks (`litels3d/flops.py`). thop counts a layer that is referenced several times in
  the network more than once, which gives 4.5 and 7.7 times larger values for DynUNet and nnU-Net.
* The time per case runs from the four volumes in memory to the label map, without reading from disk. nnU-Net was not
  timed on the CPU.
