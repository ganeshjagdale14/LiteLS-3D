# Reproducing the paper

There are two routes. Route A rebuilds every table and statistic from the per-case results shipped in
`results/`, in a few minutes and without a GPU. Route B re-runs the experiments from the raw data.

## Route A: from the shipped per-case results

```bash
python analysis/make_tables.py            # Tables II, III, IV, VII, VIII -> results/tables.md
python analysis/noninferiority.py         # Table V (three runs averaged per case)
python analysis/noninferiority.py --ours litels3d_ensemble
python analysis/failure_analysis.py       # Section IV-C/IV-D: median differences, worst cases, true-box scores
python analysis/external_stats.py         # Section IV-E: BraTS-Africa comparisons
python analysis/missing_sequence_stats.py # Section IV-E: missing-sequence robustness
python analysis/plot_pareto.py            # Fig. 4
```

## Route B: from the raw data

Commands assume `--set data.root=/data/GLI` (omitted below) and the released weights in `weights/`.
Times are for one RTX 5090.

| Paper item | Commands | Time |
|---|---|---|
| Split (Section III-A) | `scripts/make_split.py` checks the shipped split against your data folder | seconds |
| Localizer (III-C) | `scripts/build_localizer_cache.py`, then `scripts/train_localizer.py` | cache 30-60 min, then training |
| Segmentation network, three runs (III-E, III-G) | `scripts/train_segmenter.py`, `--seed 1`, `--seed 2` | about 19 h each |
| Baselines (III-H) | `scripts/train_segmenter.py --arch segresnet` (also `dynunet`, `swinunetr`); nnU-Net: `baselines/nnunet/README.md` | - |
| Table II, III (internal test) | `scripts/predict.py --split test ...` then `scripts/evaluate.py --split test ...` for each model | minutes per model |
| Clean-up choice (III-I) | `scripts/evaluate.py --split val --variants none cc50 cc100 cc200 cc500 wt200_tc100_et50` on validation predictions | minutes |
| Table IV (cost) | `scripts/count_macs.py` (GMACs), `scripts/profile_cost.py` for each model, `baselines/nnunet/profile_nnunet.py` | minutes |
| Failure analysis | `scripts/predict.py --split test --gt-box ...` gives the true-box predictions (`voxel_gtbox.csv`) | minutes |
| Table VII (BraTS-Africa) | `scripts/predict.py --input /data/BraTS-Africa ...`, `scripts/evaluate.py --gt-root /data/BraTS-Africa ...` | minutes |
| Table VIII (missing sequences) | `scripts/predict.py --split test --drop t1c ...` (and t1n, t2f, t2w); nnU-Net: `baselines/nnunet/predict.py --drop ...` | minutes per condition |

Write each evaluation to the folder that `analysis/` expects, for example

```bash
python scripts/predict.py  --split test --output preds/internal_test/litels3d_seed1 \
       --localizer weights/litels3d_localizer.pt --segmenter weights/litels3d_segmenter_seed1.pt
python scripts/evaluate.py --split test --pred-dir preds/internal_test/litels3d_seed1 \
       --out results/internal_test/litels3d_seed1
python scripts/predict.py  --split test --drop t1c --output preds/missing_sequence/litels3d_seed0/t1c \
       --localizer weights/litels3d_localizer.pt --segmenter weights/litels3d_segmenter_seed0.pt
python scripts/evaluate.py --split test --pred-dir preds/missing_sequence/litels3d_seed0/t1c \
       --out results/missing_sequence/litels3d_seed0/t1c
```

The layout is described in `analysis/common.py`.

## Notes on exactness

* Re-training gives networks that differ slightly from the released ones (GPU non-determinism, and run 1
  was trained without a fixed seed). The spread over three runs in Table II (at most 0.3 Dice points) shows
  the size of this effect. The released weights reproduce the reported test scores.
* Precision: the internal test scores of LiteLS-3D (Tables II, III, V) were computed in fp32
  (`inference.amp: false`, the default). The MONAI baselines on the internal test set, all BraTS-Africa and
  missing-sequence predictions (Tables VII, VIII) and all timings (Table IV) used mixed precision; add `--amp`
  to `scripts/predict.py` to match them exactly.
* The lesion-wise metric is our re-implementation of the BraTS 2023 rules (`litels3d/lesionwise.py`), not
  the organizers' script; small differences in edge cases are possible.
* The paper's experiments were run with the development version of this code; `analysis/collect_results.py`
  documents how its result files map onto `results/`. The released code implements the same final pipeline,
  and the released weights load into it unchanged.
