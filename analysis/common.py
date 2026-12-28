"""Reading the results/ folder. The layout is described in results/README.md.

<model> is one of litels3d_seed0, litels3d_seed1, litels3d_seed2 (runs 1 to 3 in the paper), litels3d_ensemble,
segresnet, dynunet, swinunetr, hdcnet, dmfnet, nnunet, nnunet_nomirror, wholevolume. 'litels3d' in the analysis
scripts means the three runs averaged per case.
"""
import csv
import os

import numpy as np

from litels3d.stats import REGIONS, column, read_rows

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEEDS = ["litels3d_seed0", "litels3d_seed1", "litels3d_seed2"]
LABELS = {"hdcnet": "HDC-Net", "dmfnet": "DMFNet", "segresnet": "SegResNet", "dynunet": "DynUNet", "swinunetr": "SwinUNETR",
          "nnunet": "nnU-Net v2", "nnunet_nomirror": "nnU-Net v2 w/o TTA", "wholevolume": "Whole-volume control",
          "litels3d": "LiteLS-3D (proposed)", "litels3d_ensemble": "LiteLS-3D x 3 (proposed)",
          "litels3d_seed0": "LiteLS-3D, run 1", "litels3d_seed1": "LiteLS-3D, run 2", "litels3d_seed2": "LiteLS-3D, run 3"}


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
    """Per-case values; for 'litels3d' (a list of run dicts) the per-case mean over the runs."""
    if isinstance(data, list):
        return np.mean([column(d, ids, key) for d in data], axis=0)
    return column(data, ids, key)


def common_ids(*datas):
    sets = []
    for d in datas:
        sets += [set(x) for x in d] if isinstance(d, list) else [set(d)]
    return sorted(set.intersection(*sets))


def model_means(cohort, model, fname, results=RESULTS):
    """Mean of each metric over cases. For 'litels3d': the mean and the s.d. (ddof=1) of the three run means."""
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


def table(*parts):
    """A plain CSV file under results/ as a list of dicts."""
    with open(os.path.join(RESULTS, *parts)) as f:
        return list(csv.DictReader(f))


def cost(model):
    """Parameters, GMACs, times (ms) and memory (MB) of one model, as in Table 4. Missing entries are None."""
    ops = next(r for r in table("cost", "operations.csv") if r["model"] == model)
    out = {"params": int(ops["params"]), "gmacs": float(ops["gmacs_per_case"])}
    tim = [r for r in table("cost", "timings.csv") if r["model"] == model]
    for key, machine in (("rtx5090", "RTX 5090"), ("t1000", "T1000 8 GB"), ("cpu", "CPU 20 threads"), ("cpu4", "CPU 4 threads")):
        t = [float(r["time_ms"]) for r in tim if r["machine"] == machine]
        out[key] = float(np.mean(t)) if t else None
    out["rtx5090_mb"] = max(float(r["peak_gpu_mb"]) for r in tim if r["machine"] == "RTX 5090")
    return out


def out_dir(results=RESULTS):
    d = os.path.join(results, "stats")
    os.makedirs(d, exist_ok=True)
    return d
