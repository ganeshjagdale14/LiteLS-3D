"""Statistics on BraTS-Africa (Section IV-E): every pair of Table VII, voxel-wise and lesion-wise,
with Holm correction within each kind. Writes results/stats/stats_brats_africa.csv.

    python analysis/external_stats.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.compare_models import compare, show
from analysis.common import out_dir
from litels3d.stats import SEED, write_rows


def main():
    rng = np.random.default_rng(SEED)
    out = []
    for kind, fname in (("voxel", "voxel.csv"), ("lesion-wise", "lesionwise_cc200.csv")):
        part = compare("brats_africa", fname, rng=rng, kind=kind)
        show(part, f"BraTS-Africa, {kind} Dice (differences in Dice points)")
        out += part
    write_rows(out, os.path.join(out_dir(), "stats_brats_africa.csv"))
    print("saved results/stats/stats_brats_africa.csv")


if __name__ == "__main__":
    main()
