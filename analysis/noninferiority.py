"""Non-inferiority of LiteLS-3D to nnU-Net on the internal test set (Section III-J, Table 5).

    python analysis/noninferiority.py                          # three runs averaged per case
    python analysis/noninferiority.py --ours litels3d_ensemble

Non-inferior at margin delta  <=>  the lower limit of the 95% paired-bootstrap interval of (ours - nnU-Net)
lies above -delta. The primary margin (1 Dice point) was set before the non-inferiority analysis; 2 points is the
second margin of the paper. Lesion-wise scores come from the official BraTS 2023 code. Writes results/stats/noninferiority[_<ours>].csv.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import common_ids, out_dir, per_case, rows
from litels3d.stats import REGIONS, SEED, bootstrap_ci, column, noninferiority_p, write_rows

MARGINS, PRIMARY = [0.01, 0.02], 0.01
ANALYSES = [("voxel Dice", "voxel.csv"), ("lesion-wise Dice", "lesionwise_cc200.csv")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ours", default="litels3d")
    p.add_argument("--reference", default="nnunet")
    a = p.parse_args()
    out = []
    for label, fname in ANALYSES:
        # the voxel-wise rows share one random stream, every lesion-wise row starts from the seed (as in the paper)
        rng = np.random.default_rng(SEED) if fname == "voxel.csv" else None
        ours, ref = rows("internal_test", a.ours, fname), rows("internal_test", a.reference, fname)
        ids = common_ids(ours, ref)
        print(f"\n{label}: {a.ours} minus {a.reference}, n = {len(ids)} (Dice points)")
        print(f"{'region':<8}{'ours':>8}{'ref':>8}{'diff':>8}{'95% CI':>20}  " + "  ".join(f"NI@{m * 100:g}" for m in MARGINS))
        for r in REGIONS:
            y, n = per_case(ours, ids, f"{r}_dice"), per_case(ref, ids, f"{r}_dice")
            d = y - n
            lo, hi = bootstrap_ci(d, rng)
            flags = ["yes" if lo > -m else "no" for m in MARGINS]
            print(f"{r:<8}{y.mean():>8.4f}{n.mean():>8.4f}{100 * d.mean():>+8.2f}   [{100 * lo:+.2f}, {100 * hi:+.2f}]  "
                  + "  ".join(f"{f:>4}" for f in flags))
            runs = {}
            if isinstance(ours, list):               # each training run on its own
                lows = [bootstrap_ci(column(x, ids, f"{r}_dice") - n)[0] for x in ours]
                runs = {f"runs_NI_{m * 100:g}pt": f"{sum(v > -m for v in lows)}/{len(lows)}" for m in MARGINS}
                print("        single runs non-inferior: " + "  ".join(f"{m * 100:g} pt {runs[f'runs_NI_{m * 100:g}pt']}" for m in MARGINS))
            out.append({"analysis": label, "region": r, "n": len(ids), "ours": y.mean(), "reference": n.mean(),
                        "diff": d.mean(), "median_diff": float(np.median(d)), "ci_low": lo, "ci_high": hi,
                        **{f"NI_{m * 100:g}pt": f for m, f in zip(MARGINS, flags)}, **runs,
                        "p_wilcoxon_NI_primary": noninferiority_p(d, PRIMARY)})
    name = "noninferiority.csv" if a.ours == "litels3d" else f"noninferiority_{a.ours}.csv"
    write_rows(out, os.path.join(out_dir(), name))
    print(f"\nsaved results/stats/{name}")


if __name__ == "__main__":
    main()
