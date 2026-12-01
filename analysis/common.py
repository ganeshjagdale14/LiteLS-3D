"""Reading the results/ folder. Layout (one folder per model, per-case CSV files from scripts/evaluate.py):

results/
  internal_test/<model>/voxel.csv, lesionwise_none.csv, lesionwise_cc200.csv, [voxel_gtbox.csv]
  brats_africa/<model>/voxel.csv, lesionwise_cc200.csv
  missing_sequence/<model>/<none|t1c|t1n|t2f|t2w>/voxel.csv
  cost/<model>.json

<model> is one of litels3d_seed0, litels3d_seed1, litels3d_seed2, litels3d_ensemble, segresnet, dynunet,
swinunetr, nnunet, nnunet_nomirror. 'litels3d' in the analysis scripts means the three seeds averaged per case.
"""
import json
import os

import numpy as np

from litels3d.stats import REGIONS, column, read_rows

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEEDS = ["litels3d_seed0", "litels3d_seed1", "litels3d_seed2"]
LABELS = {"litels3d": "LiteLS-3D (proposed)", "litels3d_ensemble": "LiteLS-3D x 3 (proposed)", "segresnet": "SegResNet",
          "dynunet": "DynUNet", "swinunetr": "SwinUNETR", "nnunet": "nnU-Net v2", "nnunet_nomirror": "nnU-Net v2 w/o TTA"}


def path(cohort, model, fname, results=RESULTS):
    return os.path.join(results, cohort, model, fname)


def exists(cohort, model, fname, results=RESULTS):
    if model == "litels3d":
        return all(os.path.exists(path(cohort, s, fname, results)) for s in SEEDS)
    return os.path.exists(path(cohort, model, fname, results))


def rows(cohort, model, fname, results=RESULTS):
    """{case: row} for one model, or a list of three such dicts for 'litels3d'."""
    if model == "litels3d":
        return [read_rows(path(cohort, s, fname, results)) for s in SEEDS]
    return read_rows(path(cohort, model, fname, results))


def per_case(data, ids, key):
    """Per-case values; for 'litels3d' (a list of seed dicts) the per-case mean over the seeds."""
    if isinstance(data, list):
        return np.mean([column(d, ids, key) for d in data], axis=0)
    return column(data, ids, key)


def common_ids(*datas):
    sets = []
    for d in datas:
        sets += [set(x) for x in d] if isinstance(d, list) else [set(d)]
    return sorted(set.intersection(*sets))


def model_means(cohort, model, fname, results=RESULTS):
    """Mean of each metric over cases. For 'litels3d': the mean and the s.d. (ddof=1) of the three seed means."""
    def means(d):
        out = {}
        for r in REGIONS:
            for m in ("dice", "hd95"):
                v = column(d, sorted(d), f"{r}_{m}")
                out[f"{r}_{m}"] = float(np.nanmean(v))
        out["mean_dice"] = float(np.mean([out[f"{r}_dice"] for r in REGIONS]))
        return out
    data = rows(cohort, model, fname, results)
    if isinstance(data, list):
        per = [means(d) for d in data]
        return ({k: float(np.mean([p[k] for p in per])) for k in per[0]},
                {k: float(np.std([p[k] for p in per], ddof=1)) for k in per[0]})
    return means(data), None


def cost(name, results=RESULTS):
    p = os.path.join(results, "cost", f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def out_dir(results=RESULTS):
    d = os.path.join(results, "stats")
    os.makedirs(d, exist_ok=True)
    return d
