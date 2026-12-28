"""Paired statistics (Section III-J): bootstrap confidence intervals, Wilcoxon tests, Holm correction and
non-inferiority. All comparisons are paired by case."""
import csv

import numpy as np
from scipy.stats import wilcoxon

N_BOOT, SEED = 10000, 42
REGIONS = ["WT", "TC", "ET"]


def read_rows(path):
    with open(path) as f:
        return {r["patient_id"]: r for r in csv.DictReader(f)}


def column(rows, ids, key):
    """Per-case values of one column; 'mean_dice' is the mean of the three region Dice scores."""
    if key == "mean_dice":
        return np.array([np.mean([float(rows[i][f"{r}_dice"]) for r in REGIONS]) for i in ids])
    return np.array([float(rows[i][key]) if rows[i][key] not in ("", "nan") else np.nan for i in ids])


def seed_average(row_sets, ids, key):
    """Per-case average over several training seeds."""
    return np.mean([column(rows, ids, key) for rows in row_sets], axis=0)


def bootstrap_ci(d, rng=None, n_boot=N_BOOT):
    rng = rng if rng is not None else np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(d):
    d = d[~np.isnan(d)]
    if d.size == 0 or not np.any(d != 0):
        return 1.0
    try:
        return float(wilcoxon(d).pvalue)
    except ValueError:
        return float("nan")


def holm(pvalues):
    ps = np.asarray(pvalues, dtype=float)
    order = np.argsort(np.where(np.isnan(ps), np.inf, ps))
    adj, running, m = np.full(len(ps), np.nan), 0.0, int(np.sum(~np.isnan(ps)))
    for rank, i in enumerate(order):
        if np.isnan(ps[i]):
            continue
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def paired_comparison(a, b, rng=None, margins=(0.01, 0.02)):
    """a - b per case: mean, median, 95% bootstrap CI, two-sided Wilcoxon p, non-inferiority flags (Eq. 20)."""
    keep = ~(np.isnan(a) | np.isnan(b))
    d = a[keep] - b[keep]
    lo, hi = bootstrap_ci(d, rng)
    out = {"n": int(d.size), "a": float(a[keep].mean()), "b": float(b[keep].mean()), "diff": float(d.mean()),
           "median_diff": float(np.median(d)), "ci_low": lo, "ci_high": hi, "p": wilcoxon_p(d)}
    for m in margins:
        out[f"NI_{m * 100:g}pt"] = "yes" if lo > -m else "no"
    return out


def noninferiority_p(d, margin):
    """One-sided Wilcoxon test of d + margin > 0, reported for comparison with earlier work."""
    try:
        return float(wilcoxon(d + margin, alternative="greater").pvalue)
    except ValueError:
        return float("nan")


def write_rows(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
