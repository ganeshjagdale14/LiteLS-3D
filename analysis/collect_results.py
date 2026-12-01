"""Copies the per-case result files of the original development runs into the results/ layout.

The experiments in the paper were run with the development code, which stored its results under
runs/GLI/<run folder>/eval_*.csv. This script gathers them, renamed, so that the analysis scripts and
make_tables.py reproduce every table from them without a GPU.

    python analysis/collect_results.py --runs /path/to/runs/GLI

The cost files in results/cost/ are not copied here: they are written by scripts/profile_cost.py,
baselines/nnunet/profile_nnunet.py and scripts/count_macs.py.
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.common import RESULTS  # noqa: E402

V, GT = "eval_predicted_crop_maskloc_per_patient.csv", "eval_gt_crop_per_patient.csv"
LW = "eval_predicted_crop_maskloc_lesionwise_pp-{}_per_patient.csv"
INTERNAL = {
    "litels3d_seed0": "seg_gli_stage3_plus_3ddsc_native",
    "litels3d_seed1": "seg_gli_stage3_plus_3ddsc_native_s1",
    "litels3d_seed2": "seg_gli_stage3_plus_3ddsc_native_s2",
    "litels3d_ensemble": "seg_gli_stage3_plus_3ddsc_native_ens3",
    "segresnet": "seg_gli_baseline_segresnet_native",
    "dynunet": "seg_gli_baseline_dynunet_native",
    "swinunetr": "seg_gli_baseline_swinunetr_native",
}
NNUNET = {"nnunet": "seg_gli_baseline_nnunet", "nnunet_nomirror": "seg_gli_baseline_nnunet_nomirror"}
AFRICA = {"litels3d_seed0": "ours_seed_native", "litels3d_seed1": "ours_seed_native_s1",
          "litels3d_seed2": "ours_seed_native_s2", "litels3d_ensemble": "ours_ensemble",
          "segresnet": "segresnet", "dynunet": "dynunet", "swinunetr": "swinunetr", "nnunet": "nnunet"}
MISSING = {"litels3d_seed0": "ours", "nnunet": "nnunet"}
CONDITIONS = ["none", "t1c", "t1n", "t2f", "t2w"]


def copy(src, dst, report):
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        report.append(("ok", dst))
    else:
        report.append(("missing", src))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="the runs/GLI folder of the development code")
    p.add_argument("--results", default=RESULTS)
    a = p.parse_args()
    rep = []
    j = os.path.join
    for model, run in INTERNAL.items():
        d = j(a.runs, run)
        copy(j(d, V), j(a.results, "internal_test", model, "voxel.csv"), rep)
        if model.startswith("litels3d"):
            for v in ("none", "cc200"):
                copy(j(d, LW.format(v)), j(a.results, "internal_test", model, f"lesionwise_{v}.csv"), rep)
        if model != "litels3d_ensemble":
            copy(j(d, GT), j(a.results, "internal_test", model, "voxel_gtbox.csv"), rep)
    for model, run in NNUNET.items():
        d = j(a.runs, run)
        copy(j(d, "eval_nnunet_per_patient.csv"), j(a.results, "internal_test", model, "voxel.csv"), rep)
        for v in ("none", "cc200"):
            copy(j(d, f"eval_nnunet_lesionwise_{v}_per_patient.csv"), j(a.results, "internal_test", model, f"lesionwise_{v}.csv"), rep)
    for model, src in AFRICA.items():
        d = j(a.runs, "external_africa")
        copy(j(d, f"eval_{src}_per_patient.csv"), j(a.results, "brats_africa", model, "voxel.csv"), rep)
        copy(j(d, f"eval_{src}_lesionwise_cc200_per_patient.csv"), j(a.results, "brats_africa", model, "lesionwise_cc200.csv"), rep)
    for model, src in MISSING.items():
        for c in CONDITIONS:
            d = j(a.runs, "missing_modality")
            copy(j(d, f"eval_{src}_missing-{c}_per_patient.csv"), j(a.results, "missing_sequence", model, c, "voxel.csv"), rep)
    ok = [r for r in rep if r[0] == "ok"]
    miss = [r for r in rep if r[0] == "missing"]
    print(f"copied {len(ok)} files into {a.results}")
    for _, m in miss:
        print("  not found:", m)


if __name__ == "__main__":
    main()
