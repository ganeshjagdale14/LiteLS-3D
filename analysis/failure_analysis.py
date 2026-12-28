"""Where does LiteLS-3D lose to nnU-Net (Section IV-C/IV-D)? For each region: mean and median per-case
difference, the share of the gap carried by the ten worst cases, the score with the ground-truth box, and
whether each of the 12 worst cases is a localization failure (true-box Dice more than 5 points above the
predicted-box Dice) or a segmentation failure.

    python analysis/failure_analysis.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import common_ids, out_dir, per_case, rows
from litels3d.stats import REGIONS, write_rows

TOP, LOC_DROP = 12, 0.05


def main():
    ours, gtbox, nn = (rows("internal_test", "litels3d", "voxel.csv"), rows("internal_test", "litels3d", "voxel_gtbox.csv"),
                       rows("internal_test", "nnunet", "voxel.csv"))
    ids = common_ids(ours, gtbox, nn)
    out = []
    for r in REGIONS:
        y, g, n = (per_case(x, ids, f"{r}_dice") for x in (ours, gtbox, nn))
        d = y - n
        order = np.argsort(d)
        print(f"\n--- {r} (n = {len(ids)}) ---")
        print(f"mean diff {100 * d.mean():+.2f} | median {100 * np.median(d):+.2f} | ten worst cases carry "
              f"{100 * d[order[:10]].sum() / d.sum():.0f}% of the gap | without them {100 * np.delete(d, order[:10]).mean():+.2f}")
        print(f"with the ground-truth box: {g.mean():.4f} (predicted box {y.mean():.4f}); gap to nnU-Net {100 * (g - n).mean():+.2f}")
        n_loc = 0
        for j in order[:TOP]:
            cause = "localization" if g[j] - y[j] > LOC_DROP else "segmentation"
            n_loc += cause == "localization"
            out.append({"region": r, "case": ids[j], "ours": y[j], "ours_true_box": g[j], "nnunet": n[j], "diff": d[j], "cause": cause})
        print(f"{n_loc} of the {TOP} worst cases are localization failures")
    write_rows(out, os.path.join(out_dir(), "failure_analysis.csv"))
    print("saved results/stats/failure_analysis.csv")


if __name__ == "__main__":
    main()
