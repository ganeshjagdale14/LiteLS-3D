"""Rebuilds the result tables of the paper (Tables 2 to 9) from the files in results/ (no GPU needed).

    python analysis/make_tables.py            # prints the tables and writes results/tables.md

Table 1 of the paper lists values from the literature and is not part of this script.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from analysis.common import LABELS, RESULTS, SEEDS, common_ids, cost, exists, model_means, per_case, rows, table
from litels3d.stats import REGIONS, SEED, bootstrap_ci, column, read_rows

MODELS = ["hdcnet", "dmfnet", "segresnet", "dynunet", "swinunetr", "nnunet", "nnunet_nomirror", "litels3d", "litels3d_ensemble"]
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


def ci(d, rng=None):
    """95% bootstrap interval in Dice points. Without rng, the row starts from seed 42; with rng, the rows of a
    table share one random stream. Each table does this as in the paper, so the last digit agrees too."""
    lo, hi = bootstrap_ci(d, rng)
    return 100 * lo, 100 * hi


def table_2():
    emit("**Table 2.** Internal test set (187 cases), voxel-wise. LiteLS-3D: mean ± s.d. over three runs.")
    body = []
    for mdl in MODELS:
        m, sd = model_means("internal_test", mdl, "voxel.csv")
        body.append([LABELS[mdl]] + [fmt(m, sd, f"{r}_dice", ".4f") for r in REGIONS] + [fmt(m, sd, "mean_dice", ".4f")]
                    + [format(m[f"{r}_hd95"], ".2f") for r in REGIONS])
    md_table(["Method", "Dice WT", "Dice TC", "Dice ET", "Dice mean", "HD95 WT", "HD95 TC", "HD95 ET"], body)


def table_3():
    emit("**Table 3.** Internal test set, lesion-wise Dice and HD95 (mm) from the official BraTS 2023 code, after removing "
         "components < 200 voxels.")
    body = []
    for mdl in ["nnunet", "nnunet_nomirror", "litels3d", "litels3d_ensemble"]:
        m, _ = model_means("internal_test", mdl, "lesionwise_cc200.csv")
        body.append([LABELS[mdl]] + [format(m[f"{r}_dice"], ".4f") for r in REGIONS] + [format(m[f"{r}_hd95"], ".2f") for r in REGIONS])
    md_table(["Method", "Dice WT", "Dice TC", "Dice ET", "HD95 WT", "HD95 TC", "HD95 ET"], body)


def table_4():
    emit("**Table 4.** Cost per case (batch size 1, reading from disk excluded). RTX 5090: mean of two runs over 20 validation cases, "
         "higher peak memory of the two; T1000: 20 cases; CPU: Core i7-14700T, 20 threads, 5 cases.")
    body = []
    for mdl in MODELS[:7] + ["wholevolume"] + MODELS[7:]:
        c, (m, _) = cost(mdl), model_means("internal_test", mdl, "voxel.csv")
        g = c["gmacs"]
        sec = lambda v: "-" if v is None else f"{v / 1000:.2f}"
        body.append([LABELS[mdl], f"{c['params'] / 1e6:.2f}", f"{g:,.1f}" if g < 3000 else f"{g:,.0f}", f"{c['rtx5090']:,.0f}",
                     f"{c['rtx5090_mb']:,.0f}", sec(c["t1000"]), sec(c["cpu"]), f"{m['mean_dice']:.4f}"])
    md_table(["Method", "Params (M)", "GMACs", "RTX 5090 (ms)", "Memory (MB)", "T1000 (s)", "CPU (s)", "Dice mean"], body)


def table_5():
    emit("**Table 5.** LiteLS-3D minus nnU-Net v2 on the internal test set (Dice points). NI: non-inferior at the margin.")
    body = []
    for mdl in ("litels3d", "litels3d_ensemble"):
        for metric, fname in (("Voxel-wise Dice", "voxel.csv"), ("Lesion-wise Dice", "lesionwise_cc200.csv")):
            a, b = rows("internal_test", mdl, fname), rows("internal_test", "nnunet", fname)
            ids = common_ids(a, b)
            rng = np.random.default_rng(SEED) if fname == "voxel.csv" else None
            for r in REGIONS:
                ref = per_case(b, ids, f"{r}_dice")
                d = per_case(a, ids, f"{r}_dice") - ref
                lo, hi = ci(d, rng)
                runs = "-"
                if mdl == "litels3d":
                    runs = f"{sum(ci(column(x, ids, f'{r}_dice') - ref)[0] > -2 for x in a)}/3"
                body.append([LABELS[mdl], metric, r, f"{100 * d.mean():+.2f}", f"[{lo:+.2f}, {hi:+.2f}]",
                             "yes" if lo > -1 else "no", "yes" if lo > -2 else "no", runs])
    md_table(["Method", "Metric", "Region", "Mean difference", "95% CI", "NI (1 point)", "NI (2 points)", "Single runs NI (2 points)"], body)


def table_6():
    emit("**Table 6.** Design steps on the validation set (188 cases, one training run per step). Change in Dice points with respect to "
         "the previous step; *: the 95% confidence interval excludes zero.")
    steps = [("1", "3D U-Net, whole volume resized to 128^3", "15.36"), ("2", "+ tumor crop (box regression, resized to 128^3)", "15.42"),
             ("3", "+ depthwise separable convolution", "1.11"), ("4", "+ data augmentation", "1.11"),
             ("5a", "+ mask localization (crop resized to 128^3)", "1.13"), ("5b", "+ native 144^3 window (LiteLS-3D)", "1.13")]
    body, prev = [], None
    for s, what, params in steps:
        cur = read_rows(os.path.join(RESULTS, "ablation", "val", f"step{s}.csv"))
        ids, change = sorted(cur), []
        for r in REGIONS:
            if prev is not None:
                d = column(cur, ids, f"{r}_dice") - column(prev, ids, f"{r}_dice")
                lo, hi = ci(d)
                change.append(f"{100 * d.mean():+.2f}" + ("*" if lo > 0 or hi < 0 else ""))
        body.append([s, what, params] + [f"{column(cur, ids, f'{r}_dice').mean():.4f}" for r in REGIONS] + [" / ".join(change) or "-"])
        prev = cur
    md_table(["Step", "Configuration", "Params (M)", "Dice WT", "Dice TC", "Dice ET", "Change (WT / TC / ET)"], body)


def table_7():
    emit("**Table 7.** Settings of the localization stage on the validation set (188 cases, run 1), one setting changed at a time. "
         "Enlarged: windows larger than 144^3. Outside: cases with tumor outside the window (more than 1% of it).")
    data = {}
    for r in table("localizer_settings", "val_per_case.csv"):
        data.setdefault(r["setting"], {})[r["patient_id"]] = r
    names = {"default": "Default (tau 0.4, rho 0.18, component rule, 4 flips)", "components: keep all": "All components kept",
             "components: largest only": "Largest component only", "no flip TTA": "No flipping (K = 1)", "ground-truth box": "Ground-truth box"}
    body, ids, rng = [], list(data["default"]), np.random.default_rng(SEED)
    for s, d in data.items():
        diff = column(d, ids, "mean_dice") - column(data["default"], ids, "mean_dice")
        lo, hi = (0.0, 0.0) if s == "default" else ci(diff, rng)
        out = column(d, ids, "wt_fraction_outside")
        body.append([names.get(s, s)] + [f"{column(d, ids, f'{r}_dice').mean():.4f}" for r in REGIONS]
                    + ["-" if s == "default" else f"{100 * diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]",
                       str(int(column(d, ids, "window_larger_than_144").sum())), f"{int((out > 0).sum())} ({int((out > 0.01).sum())})"])
    md_table(["Setting", "Dice WT", "Dice TC", "Dice ET", "Change [95% CI]", "Enlarged", "Outside"], body)


def table_8():
    emit("**Table 8.** BraTS-Africa (95 cases) without retraining. Drop: change of the mean Dice from the internal test set (points).")
    body = []
    for mdl in ["segresnet", "dynunet", "swinunetr", "nnunet", "litels3d", "litels3d_ensemble"]:
        m, sd = model_means("brats_africa", mdl, "voxel.csv")
        mi, _ = model_means("internal_test", mdl, "voxel.csv")
        body.append([LABELS[mdl]] + [format(m[f"{r}_dice"], ".3f") for r in REGIONS]
                    + [fmt(m, sd, "mean_dice", ".4f"), f"{100 * (m['mean_dice'] - mi['mean_dice']):+.1f}"])
    md_table(["Method", "Dice WT", "Dice TC", "Dice ET", "Dice mean", "Drop"], body)


def table_9():
    emit("**Table 9.** Change of the mean Dice (points) when one sequence is set to zero at test time (187 cases). Difference: change of "
         "LiteLS-3D (mean of the runs) minus change of nnU-Net; positive means that LiteLS-3D loses less.")
    load = lambda mdl, c: read_rows(os.path.join(RESULTS, "missing_sequence", mdl, c, "voxel.csv"))
    full = {m: load(m, "none") for m in SEEDS + ["litels3d_ensemble", "nnunet"]}
    ids, body, rng = sorted(full["nnunet"]), [], np.random.default_rng(SEED)
    for c, name in (("t1c", "T1c"), ("t1n", "T1n"), ("t2f", "FLAIR"), ("t2w", "T2w")):
        loss = {m: 100 * (column(load(m, c), ids, "mean_dice") - column(full[m], ids, "mean_dice")) for m in full}
        mean = np.mean([loss[s] for s in SEEDS], axis=0)
        for s in SEEDS:                      # the single runs come first in the random stream (missing_sequence_stats.py)
            bootstrap_ci(loss[s] - loss["nnunet"], rng)
        d = mean - loss["nnunet"]
        lo, hi = bootstrap_ci(d, rng)
        body.append([name] + [f"{loss[s].mean():+.2f}" for s in SEEDS]
                    + [f"{mean.mean():+.2f}", f"{loss['litels3d_ensemble'].mean():+.2f}", f"{loss['nnunet'].mean():+.2f}",
                       f"{d.mean():+.2f}", f"[{lo:+.2f}, {hi:+.2f}]"])
    md_table(["Missing", "Run 1", "Run 2", "Run 3", "Mean", "x 3", "nnU-Net", "Difference", "95% CI"], body)


def main():
    for t in (table_2, table_3, table_4, table_5, table_6, table_7, table_8, table_9):
        t()
    with open(os.path.join(RESULTS, "tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("saved results/tables.md")


if __name__ == "__main__":
    main()
