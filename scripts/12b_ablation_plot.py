"""Replot the metric ablation from its summary table (no recomputation)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS  # noqa: E402
SUMMARY = RESULTS / "metric_ablation" / "ablation_summary.csv"
FIG = RESULTS / "figures" / "12a_metric_ablation.png"


def main() -> None:
    s = pd.read_csv(SUMMARY)
    grids = ["rho50", "rho25", "rho125", "rho0625"]
    colors = {"mean": "#4C72B0", "blur": "#55A868", "black": "#C44E52"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for fill in ("mean", "blur", "black"):
        for cohort, ls, mark in (("internal", "-", "o"), ("external", "--", "s")):
            sub = s[(s["fill"] == fill) & (s["cohort"] == cohort)].set_index("grid").reindex(grids)
            axes[0].plot(grids, sub["p"], ls=ls, marker=mark, color=colors[fill], lw=1.6,
                         label=f"{fill}, {cohort}")
    axes[0].set_ylabel("polarity gap")
    axes[0].set_xlabel("block size")
    axes[0].set_title("External minus internal stays positive in 12/12 cells")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(alpha=0.25)

    ins = s.dropna(subset=["ins_cam"]).copy()
    ins["cell"] = ins["fill"] + "\n" + ins["cohort"]
    order = ["mean\ninternal", "mean\nexternal", "blur\ninternal", "blur\nexternal"]
    ins = ins.set_index("cell").reindex(order)
    x = np.arange(len(order))
    axes[1].bar(x - 0.2, ins["ins_cam"], width=0.4, color="#4C72B0", label="CAM order")
    axes[1].bar(x + 0.2, ins["ins_rand"], width=0.4, color="#BBBBBB", label="random order")
    axes[1].set_xticks(x, order, fontsize=8)
    axes[1].set_ylabel("insertion AUC")
    axes[1].set_title("Sufficiency advantage under two fills (25% grid)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(FIG, dpi=170)
    print(f"saved {FIG}")


if __name__ == "__main__":
    main()
