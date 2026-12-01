"""Fig. 4: mean Dice on the internal test set against parameters, GMACs and time per case (log scales).

    python analysis/plot_pareto.py      # writes docs/fig4_accuracy_vs_cost.png and .pdf
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

from analysis.common import cost, exists, model_means  # noqa: E402

STYLE = {"litels3d": ("#2a78d6", True, "Proposed"), "litels3d_ensemble": ("#2a78d6", False, "Proposed, ensemble x3"),
         "nnunet": ("#eb6834", True, "nnU-Net"), "nnunet_nomirror": ("#eb6834", False, "nnU-Net, no mirroring"),
         "segresnet": ("#1baf7a", True, "SegResNet"), "dynunet": ("#eda100", True, "DynUNet"),
         "swinunetr": ("#e87ba4", True, "SwinUNETR")}


def main():
    pts = {}
    for k in STYLE:
        c = cost(k)
        if c is not None and exists("internal_test", k, "voxel.csv"):
            m, sd = model_means("internal_test", k, "voxel.csv")
            pts[k] = (c, m["mean_dice"], sd["mean_dice"] if sd else 0.0)
    if not pts:
        raise SystemExit("no cost files in results/cost")
    panels = [("Parameters (millions)", lambda c: c["params"] / 1e6), ("GMACs per case", lambda c: c.get("gmacs_per_case")),
              ("GPU inference time per case (ms)", lambda c: c["ms_per_case"])]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (xlabel, getx) in zip(axes, panels):
        for k, (c, dice, sd) in pts.items():
            x = getx(c)
            if x is None or (xlabel.startswith("Param") and k == "nnunet_nomirror"):
                continue
            color, filled, label = STYLE[k]
            ax.errorbar(x, dice, yerr=sd or None, fmt="o", ms=8, color=color, mfc=color if filled else "white",
                        mec=color, mew=2, capsize=3, zorder=3)
            ax.annotate(label, (x, dice), xytext=(7, 4), textcoords="offset points", fontsize=8, color="#333333")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel + ", log scale")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.margins(x=0.15, y=0.1)
    axes[0].set_ylabel("Mean Dice (WT, TC, ET), internal test set")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "fig4_accuracy_vs_cost")
    fig.savefig(out + ".png", dpi=300)
    fig.savefig(out + ".pdf")
    print(f"saved {out}.png / .pdf")


if __name__ == "__main__":
    main()
