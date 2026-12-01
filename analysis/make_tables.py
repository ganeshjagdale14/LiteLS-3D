"""Rebuilds the result tables of the paper from the per-case files in results/ (no GPU needed).

    python analysis/make_tables.py            # prints the tables and writes results/tables.md

Table numbers follow the manuscript: II internal test (voxel-wise), III lesion-wise, IV cost, VII BraTS-Africa,
VIII missing sequences. Table V comes from analysis/noninferiority.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import LABELS, RESULTS, cost, exists, model_means
from litels3d.stats import REGIONS, column, read_rows

MODELS = ["segresnet", "dynunet", "swinunetr", "nnunet", "nnunet_nomirror", "litels3d", "litels3d_ensemble"]
lines = []


def emit(s=""):
    print(s)
    lines.append(s)


def md_table(header, body):
    emit("| " + " | ".join(header) + " |")
    emit("|" + "---|" * len(header))
    for row in body:
        emit("| " + " | ".join(row) + " |")
    emit()


def fmt(m, sd, key, spec):
    return format(m[key], spec) + (f" ± {format(sd[key], spec)}" if sd else "")


def table_ii():
    emit("**Table II.** Internal test set, voxel-wise. LiteLS-3D: mean ± s.d. over three runs.")
    body = []
    for mdl in MODELS:
        if not exists("internal_test", mdl, "voxel.csv"):
            continue
        m, sd = model_means("internal_test", mdl, "voxel.csv")
        body.append([LABELS[mdl]] + [fmt(m, sd, f"{r}_dice", ".4f") for r in REGIONS] + [fmt(m, sd, "mean_dice", ".4f")]
                    + [format(m[f"{r}_hd95"], ".2f") for r in REGIONS])
    md_table(["Method", "Dice WT", "Dice TC", "Dice ET", "Dice mean", "HD95 WT", "HD95 TC", "HD95 ET"], body)


def table_iii():
    emit("**Table III.** Internal test set, lesion-wise Dice after removing components < 200 voxels.")
    body = []
    for mdl in ["nnunet", "nnunet_nomirror", "litels3d", "litels3d_ensemble"]:
        if exists("internal_test", mdl, "lesionwise_cc200.csv"):
            m, _ = model_means("internal_test", mdl, "lesionwise_cc200.csv")
            body.append([LABELS[mdl]] + [format(m[f"{r}_dice"], ".3f") for r in REGIONS])
    md_table(["Method", "WT", "TC", "ET"], body)


def table_iv():
    emit("**Table IV.** Cost per case on the GPU (batch 1, mixed precision, mean over the timed validation cases, reading from disk excluded).")
    body = []
    for mdl in MODELS:
        c = cost(mdl)
        if c is None or not exists("internal_test", mdl, "voxel.csv"):
            continue
        m, _ = model_means("internal_test", mdl, "voxel.csv")
        g = c.get("gmacs_per_case")
        gm = "-" if g is None else (f"{g:,.0f}" if g >= 1000 else f"{g:.1f}")
        body.append([LABELS[mdl], f"{c['params'] / 1e6:.2f}", gm,
                     f"{c['ms_per_case']:,.0f}", f"{c['peak_mb']:,.0f}", f"{m['mean_dice']:.4f}"])
    md_table(["Method", "Params (M)", "GMACs", "Time (ms)", "Mem (MB)", "Dice mean"], body)


def table_vii():
    emit("**Table VII.** BraTS-Africa without retraining. Drop: change of the mean Dice from the internal test set (points).")
    body = []
    for mdl in ["segresnet", "dynunet", "swinunetr", "nnunet", "litels3d", "litels3d_ensemble"]:
        if not exists("brats_africa", mdl, "voxel.csv"):
            continue
        m, sd = model_means("brats_africa", mdl, "voxel.csv")
        mi, _ = model_means("internal_test", mdl, "voxel.csv") if exists("internal_test", mdl, "voxel.csv") else (None, None)
        drop = "-" if mi is None else f"{100 * (m['mean_dice'] - mi['mean_dice']):+.1f}"
        body.append([LABELS[mdl]] + [format(m[f"{r}_dice"], ".3f") for r in REGIONS] + [fmt(m, sd, "mean_dice", ".4f"), drop])
    md_table(["Method", "Dice WT", "Dice TC", "Dice ET", "Dice mean", "Drop"], body)


def table_viii():
    base = os.path.join(RESULTS, "missing_sequence")
    if not os.path.isdir(base):
        return
    emit("**Table VIII.** One sequence set to zero at test time (internal test set; LiteLS-3D: run 1). Loss in mean-Dice points.")
    body = []
    for cond in ["none", "t1c", "t1n", "t2f", "t2w"]:
        row = [cond]
        for mdl in ["litels3d_seed0", "nnunet"]:
            f, f0 = os.path.join(base, mdl, cond, "voxel.csv"), os.path.join(base, mdl, "none", "voxel.csv")
            if not os.path.exists(f):
                row += ["-"] * 4
                continue
            d, d0 = read_rows(f), read_rows(f0)
            ids = sorted(d)
            vals = [float(np.mean(column(d, ids, f"{r}_dice"))) for r in REGIONS]
            full = float(np.mean(column(d0, sorted(d0), "mean_dice")))
            row += [f"{v:.3f}" for v in vals] + (["-"] if cond == "none" else [f"{100 * (np.mean(vals) - full):+.1f}"])
        body.append(row)
    md_table(["Missing", "LiteLS-3D WT", "LiteLS-3D TC", "LiteLS-3D ET", "LiteLS-3D loss", "nnU-Net WT", "nnU-Net TC", "nnU-Net ET", "nnU-Net loss"], body)


def main():
    for t in (table_ii, table_iii, table_iv, table_vii, table_viii):
        t()
    with open(os.path.join(RESULTS, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved results/tables.md")


if __name__ == "__main__":
    main()
