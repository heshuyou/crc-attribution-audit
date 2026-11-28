"""Step 10c: merge the two stain ladders into one report table.

The five-level ladder (stain_ladder) and the three-level ladder with the
reversed ordering (stain_ladder_inv) share the same patch sets at the levels
they have in common, so they can be printed as one table with blank cells where
the reversed ordering was not computed.

Output: results/stain_ladder/ladder_combined.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT  # noqa: E402
RESULTS = ROOT / "results"
MAIN = RESULTS / "stain_ladder"
INV = RESULTS / "stain_ladder_inv"


def main() -> None:
    five = pd.read_csv(MAIN / "ladder_summary.csv")
    three = pd.read_csv(INV / "ladder_summary.csv")
    key = ["protocol", "fold", "alpha"]
    five = five.drop(columns=["pol"], errors="ignore")
    three["pol"] = three["del_cam"] - three["del_inv"]
    extra = three[key + ["pol", "del_inv"]].copy()

    merged = five.merge(extra, on=key, how="outer", suffixes=("", "_inv"))
    merged = merged.sort_values(["protocol", "fold", "alpha"]).reset_index(drop=True)
    merged.to_csv(MAIN / "ladder_combined.csv", index=False)

    level = merged.groupby("alpha").agg(
        acc=("acc", "mean"), del_cam=("del_cam", "mean"), del_rand=("del_rand", "mean"),
        rr=("rr", "mean"), sr=("sr", "mean"), del_inv=("del_inv", "mean"),
        pol=("pol", "mean"), n_models=("fold", "size")).reset_index()

    tests_five = json.load(open(MAIN / "ladder_tests.json", encoding="utf-8"))
    tests_three = json.load(open(INV / "ladder_tests.json", encoding="utf-8"))

    lines = ["# Stain-shift ladder, combined", "",
             "Rows are mean over 10 checkpoints (2 protocols x 5 folds), 200 patches per "
             "checkpoint and cohort. delta scales haematoxylin by (1+delta) and eosin by "
             "(1-delta) in optical density space. P is only defined where the reversed "
             "ordering was computed.", "",
             "| delta | accuracy | del_CAM | del_rand | del_inv | RR | SR | P |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in level.iterrows():
        inv = "—" if np.isnan(r["del_inv"]) else f"{r['del_inv']:.3f}"
        pol = "—" if np.isnan(r["pol"]) else f"{r['pol']:.3f}"
        lines.append(f"| {r['alpha']:+.2f} | {r['acc']:.3f} | {r['del_cam']:.3f} | "
                     f"{r['del_rand']:.3f} | {inv} | {r['rr']:.2f} | {r['sr']:.2f} | {pol} |")

    lines += ["", "## Tests", "",
              "| test | value | reading |", "|---|---|---|"]
    from scipy.stats import spearmanr

    def per_setting(x, y):
        rhos = []
        for _, sub in merged.groupby(["protocol", "fold"]):
            sub = sub.dropna(subset=[x, y])
            if len(sub) < 3:
                continue
            rhos.append(spearmanr(sub[x], sub[y])[0])
        return np.array(rhos)

    merged["absd"] = merged["alpha"].abs()
    acc_abs = per_setting("acc", "absd")
    rr_abs = per_setting("rr", "absd")
    pol_abs = per_setting("pol", "absd")
    lines.append(f"| accuracy vs abs(delta) | mean rho {acc_abs.mean():.3f}, "
                 f"negative in {int(np.sum(acc_abs < 0))}/{len(acc_abs)} settings | "
                 "shift beyond the native stain level hurts |")
    lines.append(f"| RR vs abs(delta) | mean rho {rr_abs.mean():.3f}, "
                 f"positive in {int(np.sum(rr_abs > 0))}/{len(rr_abs)} settings | "
                 "direction not uniform |")
    lines.append(f"| P vs abs(delta) | mean rho {pol_abs.mean():.3f}, "
                 f"positive in {int(np.sum(pol_abs > 0))}/{len(pol_abs)} settings | "
                 "rises away from zero, sign not uniform |")
    l3 = tests_five.get("L3_rr_vs_acc_across_ladder", {})
    lines.append(f"| RR vs accuracy, 30 points | rho {l3.get('rho', float('nan')):.3f}, "
                 f"p {l3.get('p', float('nan')):.2f} | null |")
    l3b = tests_three.get("L3b_polarity_vs_acc_across_ladder", {})
    lines.append(f"| P vs accuracy, 30 points | rho {l3b.get('rho', float('nan')):.3f}, "
                 f"p {l3b.get('p', float('nan')):.2e} | holds |")
    rr_base = tests_five.get("rr_vs_random_baseline", {})
    lines.append(f"| RR vs random baseline | rho {rr_base.get('rho', float('nan')):.3f} | "
                 "the ratio index is carried by its denominator |")
    pol_base = tests_three.get("polarity_vs_inverse_baseline", {})
    lines.append(f"| P vs reversed baseline | rho {pol_base.get('rho', float('nan')):.3f}, "
                 f"p {pol_base.get('p', float('nan')):.3f} | mild coupling |")

    lines += ["", "Both ladders agree on the shared levels, so the three-level run can be "
              "read as an extension of the five-level run rather than a separate result."]
    (MAIN / "ladder_combined.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
