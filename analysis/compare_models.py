"""Paired comparison of LiteLS-3D with each baseline on one cohort: mean and median difference,
95% bootstrap interval, two-sided Wilcoxon test with Holm correction, non-inferiority at 1 and 2 points.

    python analysis/compare_models.py --cohort brats_africa
    python analysis/compare_models.py --cohort internal_test --metric-file lesionwise_cc200.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import common_ids, exists, out_dir, per_case, rows
from litels3d.stats import REGIONS, SEED, holm, paired_comparison, write_rows

PAIRS = [("litels3d", "nnunet"), ("litels3d", "segresnet"), ("litels3d", "dynunet"), ("litels3d", "swinunetr"),
         ("litels3d_ensemble", "nnunet")]
MORE_PAIRS = [("litels3d", "hdcnet"), ("litels3d", "dmfnet"), ("litels3d", "wholevolume"), ("wholevolume", "nnunet")]


def compare(cohort, fname, pairs=PAIRS, rng=None, kind=""):
    rng = rng if rng is not None else np.random.default_rng(SEED)
    out = []
    for a_name, b_name in pairs:
        if not (exists(cohort, a_name, fname) and exists(cohort, b_name, fname)):
            continue
        A, B = rows(cohort, a_name, fname), rows(cohort, b_name, fname)
        ids = common_ids(A, B)
        for metric in ["mean_dice"] + [f"{r}_dice" for r in REGIONS]:
            res = paired_comparison(per_case(A, ids, metric), per_case(B, ids, metric), rng)
            out.append({"kind": kind or fname, "comparison": f"{a_name} vs {b_name}", "metric": metric.replace("_dice", ""), **res})
    for r, ph in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = float(ph)
    return out


def show(out, title):
    print(f"\n{title}\n{'comparison':<32}{'metric':<7}{'A':>8}{'B':>8}{'A-B':>8}{'median':>8}{'95% CI':>20}{'p Holm':>9}{'NI@1':>6}{'NI@2':>6}")
    for r in out:
        print(f"{r['comparison']:<32}{r['metric']:<7}{r['a']:>8.4f}{r['b']:>8.4f}{100 * r['diff']:>+8.2f}{100 * r['median_diff']:>+8.2f}"
              f"   [{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}]{r['p_holm']:>9.4f}{r['NI_1pt']:>6}{r['NI_2pt']:>6}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cohort", default="internal_test", choices=["internal_test", "brats_africa"])
    p.add_argument("--metric-file", default="voxel.csv")
    a = p.parse_args()
    out = compare(a.cohort, a.metric_file, PAIRS + MORE_PAIRS)
    if not out:
        raise SystemExit("no matching result files found")
    show(out, f"{a.cohort}, {a.metric_file} (differences in Dice points; litels3d = three runs averaged per case)")
    name = f"compare_{a.cohort}_{a.metric_file.replace('.csv', '')}.csv"
    write_rows(out, os.path.join(out_dir(), name))
    print(f"saved results/stats/{name}")


if __name__ == "__main__":
    main()
