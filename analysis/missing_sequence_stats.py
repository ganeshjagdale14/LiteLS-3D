"""Missing sequences (Section IV-E, Table 9): per-case loss of mean Dice of LiteLS-3D minus that of nnU-Net, for
each training run and for the mean of the runs; the effect on the localization; and the box test for FLAIR.

    python analysis/missing_sequence_stats.py

Positive differences mean that LiteLS-3D loses less. Writes results/stats/missing_sequence.csv.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import RESULTS, SEEDS, out_dir, table
from litels3d.stats import SEED, bootstrap_ci, column, holm, read_rows, wilcoxon_p, write_rows


def load(model, condition):
    return read_rows(os.path.join(RESULTS, "missing_sequence", model, condition, "voxel.csv"))


def main():
    rng = np.random.default_rng(SEED)
    full = {m: load(m, "none") for m in SEEDS + ["nnunet"]}
    ids, out = sorted(full["nnunet"]), []
    for c in ("t1c", "t1n", "t2f", "t2w"):
        loss = {m: 100 * (column(load(m, c), ids, "mean_dice") - column(full[m], ids, "mean_dice")) for m in full}
        for label, runs in [("run 1", SEEDS[:1]), ("run 2", SEEDS[1:2]), ("run 3", SEEDS[2:]), ("mean of runs", SEEDS)]:
            d = np.mean([loss[s] for s in runs], axis=0) - loss["nnunet"]
            lo, hi = bootstrap_ci(d, rng)
            out.append({"missing": c, "ours": label, "diff_points": d.mean(), "ci_low": lo, "ci_high": hi, "p": wilcoxon_p(d)})
    for r, ph in zip(out, holm([r["p"] for r in out])):
        r["p_holm"] = float(ph)
    print("Loss of LiteLS-3D minus loss of nnU-Net, mean Dice (points)")
    for r in out:
        print(f"{r['missing']:<5}{r['ours']:<14}{r['diff_points']:>+7.2f}   [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]   p Holm {r['p_holm']:.4f}")
    write_rows(out, os.path.join(out_dir(), "missing_sequence.csv"))

    print("\nLocalization (shared by the three runs): cases with an enlarged window / tumor outside / more than 1% outside")
    loc = table("missing_sequence", "localizer_per_case.csv")
    for c in ("none", "t1c", "t1n", "t2f", "t2w"):
        rows = [r for r in loc if r["missing"] == c]
        f = np.array([float(r["wt_fraction_outside"]) for r in rows])
        print(f"{c:<5}{sum(int(r['window_larger_than_144']) for r in rows):>5}{int((f > 0).sum()):>5}{int((f > 0.01).sum()):>5}")

    print("\nMissing FLAIR: mean Dice when the window comes from the complete scan or from the scan without FLAIR (mean of runs)")
    box = table("missing_sequence", "flair_box_test.csv")
    m = {}
    for a, b in (("complete", "complete"), ("complete", "missing"), ("missing", "missing")):
        m[(a, b)] = np.mean([np.mean([float(r[f"{x}_dice"]) for x in ("WT", "TC", "ET")]) for r in box if (r["box_from"], r["input"]) == (a, b)])
        print(f"window from {a:<9} network input {b:<9} {m[(a, b)]:.4f}")
    print(f"lost {100 * (m[('complete', 'complete')] - m[('missing', 'missing')]):.1f} points; recovered with the window of the "
          f"complete scan {100 * (m[('complete', 'missing')] - m[('missing', 'missing')]):.2f} points")
    print("saved results/stats/missing_sequence.csv")


if __name__ == "__main__":
    main()
