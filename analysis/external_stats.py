"""Statistics on BraTS-Africa (Section IV-E): paired comparisons behind Table 8, voxel-wise Dice, with
Holm correction. Writes results/stats/stats_brats_africa.csv.

    python analysis/external_stats.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.compare_models import compare, show
from analysis.common import out_dir
from litels3d.stats import write_rows


def main():
    out = compare("brats_africa", "voxel.csv", kind="voxel")
    show(out, "BraTS-Africa, Dice (differences in Dice points)")
    write_rows(out, os.path.join(out_dir(), "stats_brats_africa.csv"))
    print("saved results/stats/stats_brats_africa.csv")


if __name__ == "__main__":
    main()
