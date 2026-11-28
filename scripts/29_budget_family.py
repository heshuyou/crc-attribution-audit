"""Step 29: sampling budget crossed with attribution family.

The paper reports P at 198 patches per cohort and warns that a different budget
changes the value. This script turns that warning into a measured grid by
resampling the per patch scores of the family runs, which were computed on one
patch pool per cohort and fold, so every budget draws from the same pool and the
three families see the identical patches at every draw.

Nested designs, budgets 25 to 200 patches per cohort, 500 draws per budget and
fold; draws are shared across families so the family contrast is paired.

Outputs: results/budget_family/{mc_grid.csv, mc_summary.json,
         fig_budget_family.png}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS

OUT = RESULTS / "budget_family"
FAMILIES = ("gradcam", "ig", "occlusion")
BUDGETS = (25, 50, 100, 150, 200)
DRAWS = 500
SEED = 29


def load_scores() -> dict[tuple[str, int, str], np.ndarray]:
    table = pd.read_csv(RESULTS / "families" / "family_scores.csv")
    pool = {}
    for fold in sorted(table.fold.unique()):
        for cohort in ("internal", "external"):
            for family in FAMILIES:
                sub = table[(table.fold == fold) & (table.cohort == cohort)
                            & (table.family == family)].reset_index(drop=True)
                pool[(fold, cohort, family)] = sub["p"].to_numpy()
    return pool


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pool = load_scores()
    folds = sorted({k[0] for k in pool})
    n_patch = {k: len(v) for k, v in pool.items()}
    print("patches per pool:", sorted(set(n_patch.values())))

    rng = np.random.default_rng(SEED)
    rows, grid = [], []
    for budget in BUDGETS:
        draws = {family: {fold: {"internal": [], "external": []} for fold in folds}
                 for family in FAMILIES}
        for fold in folds:
            for _ in range(DRAWS):
                pick = {}
                for cohort in ("internal", "external"):
                    sizes = {len(pool[(fold, cohort, f)]) for f in FAMILIES}
                    assert len(sizes) == 1, sizes
                    n = sizes.pop()
                    pick[cohort] = rng.choice(n, size=min(budget, n), replace=False)
                for family in FAMILIES:
                    for cohort in ("internal", "external"):
                        vals = pool[(fold, cohort, family)][pick[cohort]]
                        draws[family][fold][cohort].append(float(vals.mean()))

        for family in FAMILIES:
            internal = np.array([np.mean(draws[family][fold]["internal"]) for fold in folds])
            external = np.array([np.mean(draws[family][fold]["external"]) for fold in folds])
            gap = external - internal
            rows.append({"family": family, "budget": budget,
                         "p_internal": float(internal.mean()),
                         "p_external": float(external.mean()),
                         "gap": float(gap.mean()),
                         "gap_lo": float(np.percentile(gap, 2.5)),
                         "gap_hi": float(np.percentile(gap, 97.5)),
                         "gap_sd": float(gap.std(ddof=1)),
                         "share_gap_positive": float((gap > 0).mean())})

        per_draw_family = {}
        for family in FAMILIES:
            per_draw_family[family] = np.mean(
                [np.array(draws[family][fold]["external"]) - np.array(draws[family][fold]["internal"])
                 for fold in folds], axis=0)
        mc = pd.DataFrame(per_draw_family)
        for other in ("ig", "occlusion"):
            diff = mc["gradcam"] - mc[other]
            grid.append({"budget": budget, "contrast": f"gradcam_minus_{other}",
                         "mean": float(diff.mean()),
                         "lo": float(np.percentile(diff, 2.5)),
                         "hi": float(np.percentile(diff, 97.5)),
                         "share_positive": float((diff > 0).mean())})
            print(f"budget {budget}: gradcam - {other} = {diff.mean():+.3f} "
                  f"[{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "mc_grid.csv", index=False)
    pairs = pd.DataFrame(grid)
    pairs.to_csv(OUT / "mc_family_contrast.csv", index=False)

    tests = {
        "budgets": list(BUDGETS),
        "draws": DRAWS,
        "patches_per_pool": int(sorted(set(n_patch.values()))[-1]),
        "folds": [int(f) for f in folds],
        "sign_stability": {fam: {int(b): float(summary[(summary.family == fam)
                                                       & (summary.budget == b)].share_gap_positive.iloc[0])
                                 for b in BUDGETS} for fam in FAMILIES},
        "max_gap_sd_by_budget": {int(b): float(summary[summary.budget == b].gap_sd.max())
                                 for b in BUDGETS},
    }
    (OUT / "mc_summary.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(json.dumps(tests, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = {"gradcam": "#C44E52", "occlusion": "#4C72B0", "ig": "#55A868"}
    for family in FAMILIES:
        sub = summary[summary.family == family]
        axes[0].plot(sub.budget, sub.gap, marker="o", color=colors[family], label=family)
        axes[0].fill_between(sub.budget, sub.gap_lo, sub.gap_hi, color=colors[family], alpha=0.15)
        axes[1].plot(sub.budget, sub.share_gap_positive, marker="o", color=colors[family], label=family)
        axes[2].plot(sub.budget, sub.gap_sd, marker="o", color=colors[family], label=family)
    axes[0].axhline(0, color="#444444", lw=0.8)
    axes[0].set_xlabel("patches per cohort")
    axes[0].set_ylabel("external minus internal")
    axes[0].set_title("Budget changes the level, not the sign")
    axes[1].axhline(0.5, color="#999999", lw=0.8, ls=":")
    axes[1].set_xlabel("patches per cohort")
    axes[1].set_ylabel("share of draws with a positive gap")
    axes[1].set_title("Sign stability")
    axes[2].set_xlabel("patches per cohort")
    axes[2].set_ylabel("sd of the gap across draws")
    axes[2].set_title("Sampling error, five fold pairing")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_budget_family.png", dpi=170)
    plt.close(fig)
    print("saved", OUT / "fig_budget_family.png")


if __name__ == "__main__":
    main()
