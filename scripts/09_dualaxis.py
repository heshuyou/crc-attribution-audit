"""Step 9: dual-axis explanation audit and the redundancy ratio.

Two axes are reported separately for every checkpoint, cohort and class:

  necessity   del_cam / del_rand   > 1 means removing the top-ranked blocks hurts
                                   less than removing random blocks, i.e. the map
                                   marks evidence that is not required
  sufficiency ins_cam / ins_rand   > 1 means the ranked blocks alone recover the
                                   prediction faster than random blocks

The redundancy ratio (RR) is the necessity axis written as a ratio to the random
chance level, so it is scale-free across cohorts and architectures. The script
then asks whether RR carries predictive information about degradation:

  H1  RR is larger on the external cohort than on the matched internal cohort
  H2  classes with a larger external RR lose more external recall
  H3  checkpoints with a larger external RR show a larger accuracy drop and a
      larger calibration degradation

Inputs: results/faithfulness/*.csv (10 checkpoints, 180 patches per cohort)
Outputs: results/dualaxis/{eri_by_setting.csv,eri_by_class.csv,eri_tests.json,
         eri_table.md}, results/figures/09_dualaxis.png
"""
from __future__ import annotations

import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT  # noqa: E402
RESULTS = ROOT / "results"
FAITH_DIR = os.environ.get("FAITH_DIR", "faithfulness")
FAITH = RESULTS / FAITH_DIR
TAG = os.environ.get("TAG", "")
OUT = RESULTS / ("dualaxis" + (f"_{TAG}" if TAG else ""))
FIG = RESULTS / "figures"
PROTOCOLS = ("naive", "staingroup")
FOLDS = (1, 2, 3, 4, 5)
EXCLUDED = ("BACK",)
RNG = np.random.default_rng(20261125)


def load_rows() -> pd.DataFrame:
    frames = []
    for protocol, fold in product(PROTOCOLS, FOLDS):
        path = FAITH / f"{protocol}_fold{fold}.csv"
        frame = pd.read_csv(path)
        frame["rr"] = frame["del_cam_mean"] / frame["del_rand_mean"].clip(lower=1e-6)
        frame["sr"] = frame["ins_cam"] / frame["ins_rand"].clip(lower=1e-6)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def by_setting(rows: pd.DataFrame) -> pd.DataFrame:
    grouped = rows.groupby(["protocol", "fold", "cohort"]).agg(
        rr=("rr", "mean"), sr=("sr", "mean"),
        del_cam=("del_cam_mean", "mean"), del_rand=("del_rand_mean", "mean"),
        ins_cam=("ins_cam", "mean"), ins_rand=("ins_rand", "mean"),
        acc=("correct", "mean"), n=("rr", "size")).reset_index()
    return grouped


def by_class(rows: pd.DataFrame) -> pd.DataFrame:
    grouped = rows.groupby(["protocol", "fold", "cohort", "class"]).agg(
        rr=("rr", "mean"), sr=("sr", "mean"),
        acc=("correct", "mean"), n=("rr", "size")).reset_index()
    return grouped[~grouped["class"].isin(EXCLUDED)].reset_index(drop=True)


def bootstrap_ci(values: np.ndarray, draws: int = 5000) -> tuple[float, float]:
    means = [RNG.choice(values, size=len(values), replace=True).mean() for _ in range(draws)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def spearman_within(frame: pd.DataFrame, value: str, target: str,
                    group: tuple[str, ...]) -> dict:
    """Average within-group Spearman rho, with a permutation null."""
    from scipy.stats import spearmanr

    observed = []
    parts = []
    for keys, sub in frame.groupby(list(group)):
        if sub[value].nunique() < 3:
            continue
        rho = spearmanr(sub[value], sub[target]).correlation
        observed.append(rho)
        parts.append(sub[[value, target]])
    if not observed:
        return {"rho": float("nan"), "p": float("nan"), "n_groups": 0}
    rho_bar = float(np.mean(observed))
    nulls = []
    for _ in range(5000):
        vals = []
        for sub in parts:
            shuffled = sub[target].to_numpy().copy()
            RNG.shuffle(shuffled)
            vals.append(spearmanr(sub[value], shuffled).correlation)
        nulls.append(np.mean(vals))
    nulls = np.array(nulls)
    p = float((np.sum(np.abs(nulls) >= abs(rho_bar)) + 1) / (len(nulls) + 1))
    return {"rho": rho_bar, "p": p, "n_groups": len(observed),
            "n_units": int(sum(len(p_) for p_ in parts))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    setting = by_setting(rows)
    klass = by_class(rows)
    setting.to_csv(OUT / "eri_by_setting.csv", index=False)
    klass.to_csv(OUT / "eri_by_class.csv", index=False)

    tests: dict = {"definition": {
        "rr": "del_cam_mean / del_rand_mean (necessity axis, 1 = behaves like random)",
        "sr": "ins_cam / ins_rand (sufficiency axis, 1 = no advantage over random)",
        "excluded_classes": list(EXCLUDED)}, "h1": {}, "h2": {}, "h3": {}}

    # H1: internal versus external redundancy on the same checkpoint
    pairs = []
    for protocol, fold in product(PROTOCOLS, FOLDS):
        piv = setting[(setting["protocol"] == protocol) & (setting["fold"] == fold)]
        pi = piv[piv["cohort"] == "internal"]["rr"]
        pe = piv[piv["cohort"] == "external"]["rr"]
        if len(pi) and len(pe):
            pairs.append({"protocol": protocol, "fold": fold,
                          "rr_internal": float(pi.iloc[0]), "rr_external": float(pe.iloc[0]),
                          "diff": float(pe.iloc[0] - pi.iloc[0])})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT / "eri_pairs.csv", index=False)
    from scipy.stats import wilcoxon

    extras = pairs["diff"].to_numpy()
    tests["h1"] = {
        "n_settings": len(pairs),
        "rr_internal_mean": float(pairs["rr_internal"].mean()),
        "rr_internal_ci": bootstrap_ci(pairs["rr_internal"].to_numpy()),
        "rr_external_mean": float(pairs["rr_external"].mean()),
        "rr_external_ci": bootstrap_ci(pairs["rr_external"].to_numpy()),
        "mean_diff": float(extras.mean()),
        "mean_diff_ci": bootstrap_ci(extras),
        "wilcoxon_p": float(wilcoxon(pairs["rr_internal"], pairs["rr_external"]).pvalue),
    }

    # H2: does redundancy predict errors for patches of the same class and cohort
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr

    def stratum_auc(frame: pd.DataFrame) -> pd.DataFrame:
        out = []
        for keys, sub in frame.groupby(["protocol", "fold", "cohort", "class"]):
            if sub["correct"].nunique() < 2 or len(sub) < 8:
                continue
            auc = roc_auc_score(sub["correct"], sub["rr"])
            out.append({"protocol": keys[0], "fold": keys[1], "cohort": keys[2],
                        "class": keys[3], "auc": float(auc), "n": len(sub)})
        return pd.DataFrame(out)

    strata = stratum_auc(rows[~rows["class"].isin(EXCLUDED)])
    strata.to_csv(OUT / "eri_within_class_auc.csv", index=False)
    h2 = {"strata": strata.to_dict("records")}
    for cohort in ("internal", "external"):
        part = strata[strata["cohort"] == cohort]
        h2[cohort] = {"mean_auc": float(part["auc"].mean()), "n_strata": int(len(part)),
                      "ci": bootstrap_ci(part["auc"].to_numpy()),
                      "share_below_half": float((part["auc"] < 0.5).mean())}
    # permutation null: shuffle the redundancy score inside each stratum
    obs = h2["external"]["mean_auc"]
    nulls = []
    keysets = [g for _, g in rows[~rows["class"].isin(EXCLUDED)].groupby(
        ["protocol", "fold", "cohort", "class"]) if g["correct"].nunique() >= 2 and len(g) >= 8]
    cohort_mask = [g["cohort"].iloc[0] for g in keysets]
    for _ in range(3000):
        vals = []
        for g, c in zip(keysets, cohort_mask):
            if c != "external":
                continue
            shuffled = g["rr"].to_numpy().copy()
            RNG.shuffle(shuffled)
            vals.append(roc_auc_score(g["correct"], shuffled))
        nulls.append(np.mean(vals))
    nulls = np.array(nulls)
    h2["external_permutation_p"] = float((np.sum(np.abs(nulls - 0.5) >= abs(obs - 0.5)) + 1)
                                         / (len(nulls) + 1))
    pooled = (klass[klass["cohort"] == "external"]
              .groupby("class").agg(rr=("rr", "mean"), acc=("acc", "mean")).reset_index())
    rho_c, p_c = spearmanr(pooled["rr"], pooled["acc"])
    h2["class_level"] = {"rho": float(rho_c), "p": float(p_c), "n": int(len(pooled)),
                         "table": pooled.sort_values("rr").to_dict("records")}

    # H2b: within-class change in redundancy across cohorts predicts the class recall drop
    wide = klass.pivot_table(index=["protocol", "fold", "class"],
                             columns="cohort", values=["rr", "acc"]).reset_index()
    wide.columns = ["protocol", "fold", "class", "acc_ext", "acc_int", "rr_ext", "rr_int"]
    wide["rr_delta"] = wide["rr_ext"] - wide["rr_int"]
    wide.to_csv(OUT / "eri_class_delta.csv", index=False)
    h2b = {}
    for protocol in PROTOCOLS:
        sub = wide[wide["protocol"] == protocol].groupby("class").agg(
            rr_delta=("rr_delta", "mean"), acc_ext=("acc_ext", "mean")).reset_index()
        r, p = spearmanr(sub["rr_delta"], sub["acc_ext"])
        h2b[protocol] = {"rho": float(r), "p": float(p), "n": int(len(sub)),
                         "table": sub.sort_values("rr_delta").to_dict("records")}
    h2b["pooled_within_fold"] = spearman_within(wide, "rr_delta", "acc_ext",
                                                ("protocol", "fold"))
    tests["h2b"] = h2b
    tests["h2"] = h2

    # H3: does external redundancy predict the cohort gap and calibration drift
    cal = pd.read_csv(RESULTS / "03h_calibration.csv")
    merged = setting[setting["cohort"] == "external"].merge(
        cal[["protocol", "fold", "acc_in", "acc_ext", "ece_in_raw", "ece_ext_raw"]],
        on=["protocol", "fold"], how="left")
    merged["acc_gap"] = merged["acc_ext"] - merged["acc_in"]
    merged["ece_gap"] = merged["ece_ext_raw"] - merged["ece_in_raw"]
    merged.to_csv(OUT / "eri_setting_targets.csv", index=False)
    from scipy.stats import spearmanr

    tests["h3"] = {
        "rr_vs_acc_gap": {"rho": float(spearmanr(merged["rr"], merged["acc_gap"]).correlation),
                          "p": float(spearmanr(merged["rr"], merged["acc_gap"]).pvalue),
                          "n": int(len(merged))},
        "rr_vs_ece_gap": {"rho": float(spearmanr(merged["rr"], merged["ece_gap"]).correlation),
                          "p": float(spearmanr(merged["rr"], merged["ece_gap"]).pvalue),
                          "n": int(len(merged))},
        "sr_vs_acc_gap": {"rho": float(spearmanr(merged["sr"], merged["acc_gap"]).correlation),
                          "p": float(spearmanr(merged["sr"], merged["acc_gap"]).pvalue),
                          "n": int(len(merged))},
    }

    with open(OUT / "eri_tests.json", "w", encoding="utf-8") as fh:
        json.dump(tests, fh, indent=2, default=float)

    write_table(setting, pairs, klass, tests)
    plot(pairs, klass, merged)
    print(json.dumps(tests, indent=2, default=float))


def write_table(setting, pairs, klass, tests) -> None:
    lines = ["# Dual-axis explanation audit", "",
             "## Redundancy ratio per checkpoint and cohort", "",
             "| protocol | fold | cohort | RR | SR | del_cam | del_rand | ins_cam | ins_rand | accuracy |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for rec in setting.to_dict("records"):
        lines.append(f"| {rec['protocol']} | {rec['fold']} | {rec['cohort']} | {rec['rr']:.3f} | "
                     f"{rec['sr']:.3f} | {rec['del_cam']:.3f} | {rec['del_rand']:.3f} | "
                     f"{rec['ins_cam']:.3f} | {rec['ins_rand']:.3f} | {rec['acc']:.3f} |")
    h1 = tests["h1"]
    lines += ["", "## H1 redundancy grows under cohort shift", "",
              f"- RR internal: {h1['rr_internal_mean']:.3f} "
              f"[{h1['rr_internal_ci'][0]:.3f}, {h1['rr_internal_ci'][1]:.3f}]",
              f"- RR external: {h1['rr_external_mean']:.3f} "
              f"[{h1['rr_external_ci'][0]:.3f}, {h1['rr_external_ci'][1]:.3f}]",
              f"- mean paired difference: {h1['mean_diff']:.3f} "
              f"[{h1['mean_diff_ci'][0]:.3f}, {h1['mean_diff_ci'][1]:.3f}], "
              f"Wilcoxon p = {h1['wilcoxon_p']:.4f} (n = {h1['n_settings']})",
              "", "## H2 redundancy predicts errors within the same class and cohort", ""]
    for cohort in ("internal", "external"):
        d = tests["h2"][cohort]
        lines.append(f"- {cohort}: mean AUC = {d['mean_auc']:.3f} "
                     f"[{d['ci'][0]:.3f}, {d['ci'][1]:.3f}] over {d['n_strata']} strata, "
                     f"share of strata below 0.5 = {d['share_below_half']:.2f}")
    lines.append(f"- permutation p (external) = {tests['h2']['external_permutation_p']:.4f}")
    d = tests["h2"]["class_level"]
    lines.append(f"- class-level table: rho = {d['rho']:.3f}, p = {d['p']:.4f}, n = {d['n']} classes")
    lines += ["", "## H2b within-class redundancy change predicts the class recall drop", ""]
    for key in PROTOCOLS + ("pooled_within_fold",):
        d = tests["h2b"][key]
        lines.append(f"- {key}: rho = {d['rho']:.3f}, p = {d['p']:.4f}, "
                     f"groups = {d.get('n_groups', d.get('n'))}, units = {d.get('n_units', '')}")
    lines += ["", "## H3 checkpoint-level prediction of degradation", ""]
    for key, d in tests["h3"].items():
        lines.append(f"- {key}: rho = {d['rho']:.3f}, p = {d['p']:.4f}, n = {d['n']}")
    (OUT / "eri_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(pairs: pd.DataFrame, klass: pd.DataFrame, merged: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for _, rec in pairs.iterrows():
        axes[0].plot([0, 1], [rec["rr_internal"], rec["rr_external"]], color="#888888", lw=1, alpha=0.6)
        axes[0].scatter([0, 1], [rec["rr_internal"], rec["rr_external"]],
                        color=["#4C72B0", "#C44E52"], s=26, zorder=3)
    axes[0].axhline(1.0, color="gray", ls=":", lw=1)
    axes[0].text(0.05, 1.02, "CAM = random", fontsize=7, color="gray")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["internal", "external"])
    axes[0].set_ylabel("redundancy ratio (del_CAM / del_rand)")
    axes[0].set_title("H1 redundancy grows under cohort shift")

    strata = pd.read_csv(OUT / "eri_within_class_auc.csv")
    for cohort, color, offset in (("internal", "#4C72B0", -0.12), ("external", "#C44E52", 0.12)):
        part = strata[strata["cohort"] == cohort]
        xs = np.full(len(part), 0.0 if cohort == "internal" else 1.0) + offset
        axes[1].scatter(xs, part["auc"], s=16, alpha=0.55, color=color)
        axes[1].plot([0.0 if cohort == "internal" else 1.0], [part["auc"].mean()],
                     marker="_", ms=14, color=color, lw=2)
    axes[1].axhline(0.5, color="gray", ls=":", lw=1)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["internal", "external"])
    axes[1].set_xlim(-0.5, 1.5)
    axes[1].set_ylabel("AUC(redundancy -> correct), within class")
    axes[1].set_title("H2 redundancy predicts patch-level errors")

    axes[2].scatter(merged["rr"], merged["acc_gap"], s=26, color="#55A868")
    axes[2].axhline(0.0, color="gray", ls=":", lw=1)
    axes[2].set_xlabel("redundancy ratio (external)")
    axes[2].set_ylabel("external - internal accuracy")
    axes[2].set_title("H3 redundancy vs cohort gap")

    for ax in axes:
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "09_dualaxis.png", dpi=170)
    plt.close(fig)
    print(f"saved {FIG / '09_dualaxis.png'}")


if __name__ == "__main__":
    main()
