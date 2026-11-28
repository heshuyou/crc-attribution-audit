"""Aggregate the five-fold runs into mean, SD and 95% confidence intervals.

For every metric the script reports the mean over folds with a t-based 95% CI
(df = 4), plus the paired per-fold difference between the stain-grouped and the
naive protocol. With five folds the paired test is exact but weak, so the CI of
the difference is the primary evidence and the Wilcoxon p-value is reported
only as a descriptive companion.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import CLASSES, FIGURES, RESULTS

FOLD_DIR = RESULTS / "folds"
PROTOCOLS = ("naive", "staingroup")
FOLDS = (1, 2, 3, 4, 5)
T_CRIT = 2.776  # two-sided 95%, df = 4

METRICS = {
    "acc_in": ("in_domain", "accuracy"),
    "f1_in": ("in_domain", "macro_f1"),
    "ece_in": ("in_domain", "ece"),
    "acc_ext": ("external", "accuracy"),
    "f1_ext": ("external", "macro_f1"),
    "ece_ext": ("external", "ece"),
    "del_cam": ("deletion", "auc_cam"),
    "del_invcam": ("deletion", "auc_invcam"),
    "del_random": ("deletion", "auc_random"),
}
LABELS = {
    "acc_in": "In-domain accuracy",
    "f1_in": "In-domain macro F1",
    "ece_in": "In-domain ECE",
    "acc_ext": "External accuracy",
    "f1_ext": "External macro F1",
    "ece_ext": "External ECE",
    "del_cam": "Deletion AUC (Grad-CAM)",
    "del_invcam": "Deletion AUC (inverse CAM)",
    "del_random": "Deletion AUC (random blocks)",
}


def load_folds() -> pd.DataFrame:
    rows = []
    for protocol in PROTOCOLS:
        for fold in FOLDS:
            path = FOLD_DIR / f"{protocol}_fold{fold}.json"
            if not path.exists():
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            row = {"protocol": protocol, "fold": fold}
            for name, (group, key) in METRICS.items():
                row[name] = float(rec[group][key])
            for cls in CLASSES:
                row[f"recall_{cls}"] = rec["external"]["per_class_recall"][cls]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    out = []
    frame = frame.copy()
    frame["gap_acc"] = frame["acc_ext"] - frame["acc_in"]
    frame["gap_ece"] = frame["ece_ext"] - frame["ece_in"]
    frame["gap_del"] = frame["del_cam"] - frame["del_random"]
    extra = {
        "gap_acc": "Cohort gap (external - in-domain accuracy)",
        "gap_ece": "Cohort gap (external - in-domain ECE)",
        "gap_del": "Faithfulness gap (Grad-CAM - random deletion AUC)",
    }
    for protocol, sub in frame.groupby("protocol"):
        for name, label in {**LABELS, **extra}.items():
            vals = sub[name].to_numpy(dtype=float)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            half = T_CRIT * sd / np.sqrt(len(vals))
            out.append({
                "protocol": protocol, "metric": name, "label": label,
                "mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half, "n_folds": len(vals),
            })
        for cls in CLASSES:
            vals = sub[f"recall_{cls}"].to_numpy(dtype=float)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            half = T_CRIT * sd / np.sqrt(len(vals))
            out.append({
                "protocol": protocol, "metric": f"recall_{cls}", "label": f"External recall {cls}",
                "mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half, "n_folds": len(vals),
            })
    return pd.DataFrame(out)


def paired_delta(frame: pd.DataFrame) -> pd.DataFrame:
    pivot = frame.pivot_table(index="fold", columns="protocol", values=list(LABELS))
    rows = []
    for name, label in LABELS.items():
        naive = pivot[(name, "naive")].to_numpy(dtype=float)
        group = pivot[(name, "staingroup")].to_numpy(dtype=float)
        diff = group - naive
        mean = float(diff.mean())
        sd = float(diff.std(ddof=1))
        half = T_CRIT * sd / np.sqrt(len(diff))
        try:
            p = float(stats.wilcoxon(group, naive).pvalue)
        except ValueError:
            p = float("nan")
        rows.append({
            "metric": name, "label": label,
            "delta_mean": mean, "delta_sd": sd,
            "delta_ci_low": mean - half, "delta_ci_high": mean + half,
            "wilcoxon_p": p, "n_folds": int(len(diff)),
        })
    return pd.DataFrame(rows)


def make_figure(summary: pd.DataFrame, frame: pd.DataFrame, delta: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["acc_in", "acc_ext", "del_cam", "del_random"]
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.2))
    colors = {"naive": "#4C72B0", "staingroup": "#DD8452"}
    for ax, key in zip(axes[:4], keys):
        for i, protocol in enumerate(PROTOCOLS):
            row = summary[(summary["protocol"] == protocol) & (summary["metric"] == key)].iloc[0]
            vals = frame[frame["protocol"] == protocol][key].to_numpy()
            ax.errorbar(i, row["mean"], yerr=[[row["mean"] - row["ci_low"]], [row["ci_high"] - row["mean"]]],
                        fmt="o", color=colors[protocol], capsize=6, ms=7)
            ax.scatter(np.full(len(vals), i) + np.random.default_rng(3).normal(0, 0.035, len(vals)),
                       vals, s=14, color=colors[protocol], alpha=0.55, zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["naive", "grouped"], fontsize=9)
        ax.set_title(LABELS[key], fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        if key.startswith("del"):
            ax.set_ylabel("deletion AUC (lower = more faithful)")
        else:
            ax.set_ylabel("score")

    ax = axes[4]
    sel = delta[delta["metric"].isin(keys)].iloc[::-1]
    ypos = np.arange(len(sel))
    for y, (_, row) in zip(ypos, sel.iterrows()):
        color = "#C44E52" if row["delta_ci_high"] > 0 and row["delta_ci_low"] < 0 else "#55A868"
        ax.errorbar(row["delta_mean"], y,
                    xerr=[[row["delta_mean"] - row["delta_ci_low"]], [row["delta_ci_high"] - row["delta_mean"]]],
                    fmt="o", color=color, capsize=6, ms=7)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABELS[m] for m in sel["metric"]], fontsize=8)
    ax.set_xlabel("grouped - naive (95% CI)")
    ax.set_title("Paired difference across folds", fontsize=10)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Five-fold summary: accuracy, calibration and explanation faithfulness", fontsize=11)
    fig.tight_layout()
    path = FIGURES / "03f_folds_summary.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("saved", path)


def main() -> None:
    frame = load_folds()
    if frame.empty:
        raise SystemExit("no fold results found")
    summary = summarize(frame)
    delta = paired_delta(frame)
    summary.to_csv(RESULTS / "folds_summary.csv", index=False)
    delta.to_csv(RESULTS / "folds_delta.csv", index=False)
    (RESULTS / "folds_summary.json").write_text(
        json.dumps({"summary": summary.to_dict("records"), "delta": delta.to_dict("records")}, indent=1),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print()
    print(delta.to_string(index=False))
    make_figure(summary, frame, delta)


if __name__ == "__main__":
    main()
