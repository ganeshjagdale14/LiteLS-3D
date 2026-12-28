"""Mean Dice on the internal test set against the cost per case, with the values of Tables 2 and 4 (as in Fig. 4).

    python analysis/plot_cost.py      # writes results/stats/accuracy_vs_cost.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from analysis.common import LABELS, cost, model_means, out_dir  # noqa: E402

STYLE = {"litels3d": ("#1f5fbf", "o", True), "litels3d_ensemble": ("#1f5fbf", "o", False), "nnunet": ("#476a47", "s", True),
         "nnunet_nomirror": ("#855050", "s", False), "segresnet": ("#93869f", "^", True), "dynunet": ("#70605d", "D", True),
         "swinunetr": ("#a78b9e", "p", True), "hdcnet": ("#7f7f7f", "v", True), "dmfnet": ("#959668", "P", True)}
PANELS = [("Parameters (M)", lambda c: c["params"] / 1e6), ("GMACs per case", lambda c: c["gmacs"]),
          ("Time per case, RTX 5090 (ms)", lambda c: c["rtx5090"]), ("Time per case, T1000 (s)", lambda c: c["t1000"] / 1000)]


def main():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), sharey=True)
    for i, (ax, (label, x)) in enumerate(zip(axes.flat, PANELS)):
        for k, (color, marker, filled) in STYLE.items():
            m, sd = model_means("internal_test", k, "voxel.csv")
            ax.errorbar(x(cost(k)), m["mean_dice"], yerr=sd["mean_dice"] if sd else None, fmt=marker, ms=7, color=color,
                        mfc=color if filled else "white", capsize=3, ls="none", label=LABELS[k])
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 3) if i in (0, 2) else (1,)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(f"({'abcd'[i]}) {label}")
        ax.grid(True, color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean Dice")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(os.path.join(out_dir(), "accuracy_vs_cost.png"), dpi=300)
    print("saved results/stats/accuracy_vs_cost.png")


if __name__ == "__main__":
    main()
