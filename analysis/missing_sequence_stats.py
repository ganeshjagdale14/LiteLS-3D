"""Missing-sequence test (Table VIII): absolute Dice with each sequence removed, and robustness, i.e. the
per-case loss of LiteLS-3D minus the per-case loss of nnU-Net (positive = LiteLS-3D loses less).

    python analysis/missing_sequence_stats.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import RESULTS, out_dir
from litels3d.stats import REGIONS, SEED, column, holm, paired_comparison, read_rows, write_rows

OURS, REF = "litels3d_seed0", "nnunet"


def load(model, cond):
    return read_rows(os.path.join(RESULTS, "missing_sequence", model, cond, "voxel.csv"))


def main():
    rng = np.random.default_rng(SEED)
    o_full, n_full = load(OURS, "none"), load(REF, "none")
    out = []
    for c in ("t1c", "t1n", "t2f", "t2w"):
        o, n = load(OURS, c), load(REF, c)
        ids = sorted(set(o) & set(n) & set(o_full) & set(n_full))
        for metric in ["mean_dice"] + [f"{r}_dice" for r in REGIONS]:
            a, b = column(o, ids, metric), column(n, ids, metric)
            out.append({"test": "absolute", "missing": c, "metric": metric.replace("_dice", ""), **paired_comparison(a, b, rng)})
            la, lb = a - column(o_full, ids, metric), b - column(n_full, ids, metric)
            out.append({"test": "robustness", "missing": c, "metric": metric.replace("_dice", ""), **paired_comparison(la, lb, rng)})
    for test in ("absolute", "robustness"):
        sub = [r for r in out if r["test"] == test]
        for r, ph in zip(sub, holm([r["p"] for r in sub])):
            r["p_holm"] = float(ph)
        print(f"\n{test}: " + ("Dice with the sequence missing, A = LiteLS-3D, B = nnU-Net" if test == "absolute" else
                              "loss of A minus loss of B, in Dice points (positive = LiteLS-3D loses less)"))
        print(f"{'missing':<9}{'metric':<7}{'A':>9}{'B':>9}{'A-B':>8}{'95% CI':>20}{'p Holm':>9}")
        for r in sub:
            print(f"{r['missing']:<9}{r['metric']:<7}{r['a']:>9.4f}{r['b']:>9.4f}{100 * r['diff']:>+8.2f}"
                  f"   [{100 * r['ci_low']:+.2f}, {100 * r['ci_high']:+.2f}]{r['p_holm']:>9.4f}")
    write_rows(out, os.path.join(out_dir(), "stats_missing_sequence.csv"))
    print("saved results/stats/stats_missing_sequence.csv")


if __name__ == "__main__":
    main()
