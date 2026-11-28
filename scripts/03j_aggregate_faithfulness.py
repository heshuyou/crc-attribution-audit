"""Aggregate the expanded faithfulness benchmark.

Per-image rows from 03i are pooled per protocol and cohort; the fold-level mean
is the unit of analysis, so the 95% CI reflects model variability rather than
patch variability. Pointing-game rates are reported as proportions with Wilson
intervals over patches.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from common import CLASSES, FIGURES, RESULTS

T_CRIT = 2.776
SOURCE = RESULTS / "faithfulness"
METRICS = {
    "del_cam_mean": "Deletion AUC, Grad-CAM, mean fill",
    "del_rand_mean": "Deletion AUC, random blocks, mean fill",
    "del_cam_blur": "Deletion AUC, Grad-CAM, blur fill",
    "del_rand_blur": "Deletion AUC, random blocks, blur fill",
    "del_invcam_mean": "Deletion AUC, inverse CAM, mean fill",
    "ins_cam": "Insertion AUC, Grad-CAM",
    "ins_rand": "Insertion AUC, random blocks",
}


def load() -> pd.DataFrame:
    frames = []
    for path in sorted(SOURCE.glob("*.csv")):
        frames.append(pd.read_csv(path))
    frame = pd.concat(frames, ignore_index=True)
    # A glass-only patch cannot be perturbed into another decision, so its
    # deletion statistics saturate at one and would bias every comparison.
    return frame[frame["class"] != "BACK"].reset_index(drop=True)


def ci(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half = T_CRIT * sd / np.sqrt(len(values))
    return mean, mean - half, mean + half


def fold_means(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return frame.groupby(["protocol", "cohort", "fold"])[keys].mean().reset_index()


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    keys = list(METRICS) + ["pg_nuclei", "pg_tissue", "cam_mass_tissue", "top1_mass_nuclei", "correct"]
    folded = fold_means(frame, keys)
    rows = []
    for (protocol, cohort), sub in folded.groupby(["protocol", "cohort"]):
        for key in keys:
            mean, lo, hi = ci(sub[key].to_numpy())
            rows.append({"protocol": protocol, "cohort": cohort, "metric": key,
                         "label": METRICS.get(key, key), "mean": mean,
                         "ci_low": lo, "ci_high": hi, "n_folds": len(sub)})
    return pd.DataFrame(rows)


def paired(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["del_cam_mean", "del_rand_mean", "del_cam_blur", "del_rand_blur", "ins_cam", "ins_rand"]
    folded = fold_means(frame, keys)
    rows = []
    for (protocol, cohort), sub in folded.groupby(["protocol", "cohort"]):
        for a, b, name in (("del_cam_mean", "del_rand_mean", "CAM - random (mean fill)"),
                           ("del_cam_blur", "del_rand_blur", "CAM - random (blur fill)"),
                           ("ins_cam", "ins_rand", "CAM - random insertion")):
            diff = sub[a].to_numpy() - sub[b].to_numpy()
            mean, lo, hi = ci(diff)
            try:
                p = float(stats.wilcoxon(sub[a], sub[b]).pvalue)
            except ValueError:
                p = float("nan")
            rows.append({"protocol": protocol, "cohort": cohort, "contrast": name,
                         "delta_mean": mean, "delta_ci_low": lo, "delta_ci_high": hi,
                         "wilcoxon_p": p, "n_folds": len(diff)})
    return pd.DataFrame(rows)


def by_class(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (protocol, cohort, cls), sub in frame.groupby(["protocol", "cohort", "class"]):
        for key in ("del_cam_mean", "del_rand_mean", "pg_nuclei", "correct"):
            rows.append({"protocol": protocol, "cohort": cohort, "class": cls, "metric": key,
                         "mean": float(sub[key].mean()), "n": int(len(sub))})
    return pd.DataFrame(rows)


def figure(frame: pd.DataFrame, summary: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = {"naive": "#4C72B0", "staingroup": "#DD8452"}
    keys = ["del_cam_mean", "del_rand_mean", "del_invcam_mean"]
    labels = ["Grad-CAM", "Random", "Inverse CAM"]
    for ax, cohort in zip(axes[:2], ("internal", "external")):
        width = 0.35
        for j, protocol in enumerate(("naive", "staingroup")):
            vals, errs = [], []
            for key in keys:
                row = summary[(summary["protocol"] == protocol) & (summary["cohort"] == cohort)
                              & (summary["metric"] == key)].iloc[0]
                vals.append(row["mean"])
                errs.append([row["mean"] - row["ci_low"], row["ci_high"] - row["mean"]])
            pos = np.arange(len(keys)) + (j - 0.5) * width
            ax.bar(pos, vals, width, yerr=np.array(errs).T, capsize=4,
                   color=colors[protocol], label=protocol, alpha=0.85)
        ax.set_xticks(np.arange(len(keys)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("deletion AUC (lower = more faithful)")
        ax.set_title(f"{cohort} cohort", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    for j, protocol in enumerate(("naive", "staingroup")):
        sub = frame[(frame["protocol"] == protocol) & (frame["cohort"] == "external")]
        vals = [sub[k].to_numpy() for k in ("ins_cam", "ins_rand")]
        pos = np.arange(2) + (j - 0.5) * 0.35
        ax.bar(pos, [v.mean() for v in vals], 0.35, yerr=[1.96 * v.std(ddof=1) / np.sqrt(len(v)) for v in vals],
               capsize=4, color=colors[protocol], label=protocol, alpha=0.85)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Grad-CAM", "Random"], fontsize=9)
    ax.set_ylabel("insertion AUC (higher = more faithful)")
    ax.set_title("Insertion, external cohort", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Expanded faithfulness benchmark (9 classes x 20 patches, five folds)", fontsize=11)
    fig.tight_layout()
    path = FIGURES / "03i_faithfulness_full.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("saved", path)


def main() -> None:
    frame = load()
    summary = summarize(frame)
    contrasts = paired(frame)
    per_class = by_class(frame)
    summary.to_csv(RESULTS / "03i_summary.csv", index=False)
    contrasts.to_csv(RESULTS / "03i_contrasts.csv", index=False)
    per_class.to_csv(RESULTS / "03i_by_class.csv", index=False)
    (RESULTS / "03i_summary.json").write_text(
        json.dumps({"summary": summary.to_dict("records"), "contrasts": contrasts.to_dict("records")}, indent=1),
        encoding="utf-8")
    print(summary.to_string(index=False))
    print()
    print(contrasts.to_string(index=False))
    figure(frame, summary)


if __name__ == "__main__":
    main()
