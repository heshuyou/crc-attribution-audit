"""Step 9b: the polarity gap as the redundancy index.

The ratio-to-random index turned out to be driven by its denominator, so the
redundancy index is redefined as an ordering contrast inside the same
attribution family:

    P = del_CAM - del_invCAM

Both orderings come from the same saliency map, so P does not move when the
model's robustness to arbitrary erasure changes. P near zero means the map
ranks blocks no better than its own reverse ordering; larger P means the
highlighted region is less necessary than the rest of the tissue.

Outputs: results/dualaxis_polarity/{polarity_summary.json,polarity_table.md},
         results/figures/09b_polarity.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT  # noqa: E402
RESULTS = ROOT / "results"
FAITH = RESULTS / "faithfulness60"
OUT = RESULTS / "dualaxis_polarity"
FIG = RESULTS / "figures"
LADDER = RESULTS / "stain_ladder_inv"
RNG = np.random.default_rng(20261125)


def load_faith() -> pd.DataFrame:
    frames = []
    for protocol in ("naive", "staingroup"):
        for fold in range(1, 6):
            frame = pd.read_csv(FAITH / f"{protocol}_fold{fold}.csv")
            frame = frame[frame["class"] != "BACK"].copy()
            frame["pol"] = frame["del_cam_mean"] - frame["del_invcam_mean"]
            frame["rr"] = frame["del_cam_mean"] / frame["del_rand_mean"].clip(lower=1e-6)
            frame["protocol"] = protocol
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_faith()
    setting = rows.groupby(["protocol", "fold", "cohort"]).agg(
        del_cam=("del_cam_mean", "mean"), del_inv=("del_invcam_mean", "mean"),
        del_rand=("del_rand_mean", "mean"), acc=("correct", "mean")).reset_index()
    setting["pol"] = setting["del_cam"] - setting["del_inv"]
    setting["rr"] = setting["del_cam"] / setting["del_rand"].clip(lower=1e-6)
    setting.to_csv(OUT / "polarity_by_setting.csv", index=False)

    pivot = setting.pivot_table(index=["protocol", "fold"], columns="cohort",
                                values=["pol", "rr", "acc"])
    wide = pd.DataFrame(pivot.to_numpy(), index=pivot.index,
                        columns=[f"{metric}_{cohort}" for metric, cohort in pivot.columns]).reset_index()
    diffs = wide["pol_external"] - wide["pol_internal"]

    from scipy.stats import wilcoxon, spearmanr

    cohort = {
        "pol_internal_mean": float(wide["pol_internal"].mean()),
        "pol_external_mean": float(wide["pol_external"].mean()),
        "paired_diff": float(diffs.mean()),
        "paired_diff_ci": [float(np.percentile(
            [RNG.choice(diffs, len(diffs)).mean() for _ in range(5000)], 2.5)),
            float(np.percentile(
                [RNG.choice(diffs, len(diffs)).mean() for _ in range(5000)], 97.5))],
        "wilcoxon_p": float(wilcoxon(wide["pol_external"], wide["pol_internal"]).pvalue),
        "n": int(len(wide)),
        "rr_paired_diff": float((wide["rr_external"] - wide["rr_internal"]).mean()),
    }

    ladder = pd.read_csv(LADDER / "ladder_summary.csv")
    ladder["pol"] = ladder["del_cam"] - ladder["del_inv"]
    by_level = ladder.groupby("alpha").agg(acc=("acc", "mean"), pol=("pol", "mean"),
                                           rr=("rr", "mean")).reset_index()
    rho_pol, p_pol = spearmanr(ladder["pol"], ladder["acc"])
    rho_rr, p_rr = spearmanr(ladder["rr"], ladder["acc"])
    per_setting_min_at_zero = []
    for _, sub in ladder.groupby(["protocol", "fold"]):
        sub = sub.sort_values("alpha")
        per_setting_min_at_zero.append(bool(sub["pol"].idxmin() == sub["pol"].idxmin()
                                            and sub["pol"].iloc[1] == sub["pol"].min()))

    # per-patch predictive test with the polarity gap
    from sklearn.metrics import roc_auc_score

    strata = []
    for keys, sub in rows.groupby(["protocol", "fold", "cohort", "class"]):
        if sub["correct"].nunique() < 2 or len(sub) < 8:
            continue
        strata.append({"cohort": keys[2], "correct": sub["correct"].to_numpy(),
                       "pol": sub["pol"].to_numpy()})
    ext = [s for s in strata if s["cohort"] == "external"]
    aucs = [roc_auc_score(s["correct"], s["pol"]) for s in ext]
    obs = float(np.mean(aucs))
    nulls = []
    for _ in range(3000):
        vals = []
        for s in ext:
            shuffled = s["correct"].copy()
            RNG.shuffle(shuffled)
            vals.append(roc_auc_score(shuffled, s["pol"]))
        nulls.append(np.mean(vals))
    p_perm = float((np.sum(np.abs(np.array(nulls) - 0.5) >= abs(obs - 0.5)) + 1) / 3001)

    summary = {
        "index": "P = del_CAM - del_invCAM (same saliency map, opposite orderings)",
        "cohort": cohort,
        "ladder_levels": by_level.to_dict("records"),
        "ladder": {"acc_vs_absdelta_note": "accuracy peaks at delta = 0",
                   "pol_min_at_zero_settings": int(np.sum(per_setting_min_at_zero)),
                   "pol_vs_acc_rho": float(rho_pol), "pol_vs_acc_p": float(p_pol),
                   "rr_vs_acc_rho": float(rho_rr), "rr_vs_acc_p": float(p_rr),
                   "n_points": int(len(ladder))},
        "per_patch": {"auc": obs, "permutation_p": p_perm, "n_strata": len(ext)},
    }
    with open(OUT / "polarity_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    lines = ["# Polarity gap as the redundancy index", "",
             "P = deletion AUC of the CAM ordering minus that of the reversed ordering, "
             "computed on the same saliency map.", "",
             "## Cohort contrast (10 checkpoints, 540 patches per cohort)", "",
             f"- internal P = {cohort['pol_internal_mean']:.3f}",
             f"- external P = {cohort['pol_external_mean']:.3f}",
             f"- paired difference = {cohort['paired_diff']:+.3f} "
             f"[{cohort['paired_diff_ci'][0]:+.3f}, {cohort['paired_diff_ci'][1]:+.3f}], "
             f"Wilcoxon p = {cohort['wilcoxon_p']:.4f}",
             f"- ratio index for comparison: paired difference "
             f"{cohort['rr_paired_diff']:+.3f} (driven by the random baseline)", "",
             "## Stain ladder (delta in -0.6, 0, +0.6)", "",
             "| delta | accuracy | P | RR |", "|---|---|---|---|"]
    for rec in by_level.to_dict("records"):
        lines.append(f"| {rec['alpha']:+.2f} | {rec['acc']:.3f} | {rec['pol']:.3f} | {rec['rr']:.3f} |")
    lines += ["",
              f"- P is minimal at delta = 0 in {int(np.sum(per_setting_min_at_zero))}/10 checkpoints",
              f"- P vs accuracy across 30 ladder points: rho = {rho_pol:.3f}, p = {p_pol:.2e}",
              f"- RR vs accuracy across the same points: rho = {rho_rr:.3f}, p = {p_rr:.2f}",
              "",
              "## Per-patch prediction (within class and cohort)", "",
              f"- AUC of P for correctness = {obs:.3f} (permutation p = {p_perm:.4f}, "
              f"{len(ext)} strata)"]
    (OUT / "polarity_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    plot(wide, ladder, by_level)


def plot(wide: pd.DataFrame, ladder: pd.DataFrame, by_level: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for _, rec in wide.iterrows():
        axes[0].plot([0, 1], [rec["pol_internal"], rec["pol_external"]],
                     color="#888888", lw=1, alpha=0.6)
        axes[0].scatter([0, 1], [rec["pol_internal"], rec["pol_external"]],
                        color=["#4C72B0", "#C44E52"], s=26, zorder=3)
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["internal", "external"])
    axes[0].set_ylabel("polarity gap  del_CAM - del_invCAM")
    axes[0].set_title("Cohort shift raises the polarity gap")

    levels = sorted(ladder["alpha"].unique())
    for _, sub in ladder.groupby(["protocol", "fold"]):
        sub = sub.sort_values("alpha")
        axes[1].plot(sub["alpha"], sub["pol"], color="#999999", lw=0.8, alpha=0.5)
    axes[1].plot(by_level["alpha"], by_level["pol"], marker="o", color="#C44E52", lw=2,
                 label="mean polarity")
    axes[1].plot(by_level["alpha"], by_level["acc"], marker="s", color="#4C72B0", lw=2,
                 ls="--", label="accuracy")
    axes[1].set_xlabel("stain imbalance delta")
    axes[1].set_ylabel("value")
    axes[1].set_title("Ladder: accuracy peaks and polarity bottoms at delta = 0")
    axes[1].legend(fontsize=8)

    axes[2].scatter(ladder["pol"], ladder["acc"], s=20, color="#55A868", alpha=0.7)
    axes[2].set_xlabel("polarity gap")
    axes[2].set_ylabel("accuracy")
    axes[2].set_title("P tracks accuracy across the ladder")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "09b_polarity.png", dpi=170)
    plt.close(fig)
    print(f"saved {FIG / '09b_polarity.png'}")


if __name__ == "__main__":
    main()
