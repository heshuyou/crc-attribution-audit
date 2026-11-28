"""Figure for the sufficiency-versus-necessity asymmetry of Grad-CAM.

Deletion asks whether removing the attributed region destroys the prediction;
insertion asks whether adding it first is enough to recover the prediction.
Grad-CAM loses the first test and wins the second, and the two panels make that
asymmetry visible with the same random-block reference.
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from common import FIGURES, RESULTS

T_CRIT = 2.776


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(RESULTS / "faithfulness" / "*.csv")))]
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[frame["class"] != "BACK"]
    folded = frame.groupby(["protocol", "cohort", "fold"])[
        ["del_cam_mean", "del_rand_mean", "ins_cam", "ins_rand"]].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    colors = {"naive": "#4C72B0", "staingroup": "#DD8452"}
    for ax, keys, title, note in (
        (axes[0], ("del_cam_mean", "del_rand_mean"), "Deletion (necessity test)", "lower is better"),
        (axes[1], ("ins_cam", "ins_rand"), "Insertion (sufficiency test)", "higher is better"),
    ):
        width = 0.35
        positions, ticks = [], []
        for k, cohort in enumerate(("internal", "external")):
            for j, protocol in enumerate(("naive", "staingroup")):
                sub = folded[(folded.cohort == cohort) & (folded.protocol == protocol)]
                pos = k * 3 + j
                vals = [sub[keys[0]].mean(), sub[keys[1]].mean()]
                errs = [T_CRIT * sub[keys[0]].std(ddof=1) / np.sqrt(len(sub)),
                        T_CRIT * sub[keys[1]].std(ddof=1) / np.sqrt(len(sub))]
                ax.bar(pos - 0.18, vals[0], 0.34, yerr=errs[0], capsize=3, color=colors[protocol],
                       label="Grad-CAM" if pos == 0 else None, alpha=0.95)
                ax.bar(pos + 0.18, vals[1], 0.34, yerr=errs[1], capsize=3, color="#B0B0B0",
                       label="random blocks" if pos == 0 else None, alpha=0.95)
                positions.append(pos)
                ticks.append(f"{cohort[:3]}\n{protocol[:5]}")
        ax.set_xticks(positions)
        ax.set_xticklabels(ticks, fontsize=8)
        ax.set_title(f"{title} — {note}", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("deletion AUC")
    axes[1].set_ylabel("insertion AUC")
    fig.suptitle("Grad-CAM marks sufficient but not necessary evidence", fontsize=11)
    fig.tight_layout()
    path = FIGURES / "07b_sufficiency_vs_necessity.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("saved", path)

    deltas = []
    for (protocol, cohort), sub in folded.groupby(["protocol", "cohort"]):
        deltas.append({
            "protocol": protocol, "cohort": cohort,
            "delta_del": float((sub["del_cam_mean"] - sub["del_rand_mean"]).mean()),
            "delta_ins": float((sub["ins_cam"] - sub["ins_rand"]).mean()),
        })
    pd.DataFrame(deltas).to_csv(RESULTS / "07b_asymmetry.csv", index=False)
    print(pd.DataFrame(deltas).to_string(index=False))


if __name__ == "__main__":
    main()
