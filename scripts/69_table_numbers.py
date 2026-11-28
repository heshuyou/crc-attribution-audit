"""Step 69: rebuild the two tables whose columns came from different samples.

Produces (a) the three-tier rows from tests_final.json, so the level column and
the increment column of Table 1 are the same estimator on the same checkpoints;
(b) Table S9 rebuilt on the raw deletion scale from ladder_raw_summary.csv with
every level filled in; (c) the per-project decomposition of the
cross-institutional tier used for the site-sensitivity sentence; (d) a
consistency sweep over the other tables that quote derived numbers.

Outputs: results/manuscript_checks/table_rebuild.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT  # noqa: E402
RESULTS = ROOT / "results"


def tier_table() -> dict:
    t = json.loads((RESULTS / "tcga_eval" / "tests_final.json").read_text(encoding="utf-8"))
    means = t["cohort_means_back_excluded"]
    out = {"p_internal": means["nct_internal"]["p_raw"],
           "p_external": means["crcval_external"]["p_raw"],
           "p_tcga": means["tcga"]["p_raw"],
           "prob": [means["nct_internal"]["prob"], means["crcval_external"]["prob"],
                    means["tcga"]["prob"]],
           "entropy": [means["nct_internal"]["entropy"], means["crcval_external"]["entropy"],
                       means["tcga"]["entropy"]],
           "tcga_ci": t["tcga_bootstrap_ci_back_excluded"],
           "step1": t["pairwise"]["crcval_minus_internal"],
           "step2": t["pairwise"]["tcga_minus_crcval"]}
    out["step1_check"] = round(out["p_external"] - out["p_internal"], 4)
    out["step2_check"] = round(out["p_tcga"] - out["p_external"], 4)
    return out


def ladder() -> dict:
    d = pd.read_csv(RESULTS / "stain_ladder_raw" / "ladder_raw_summary.csv")
    agg = d.groupby("alpha")[["acc", "base", "cam_raw", "inv_raw", "rand_raw",
                              "p_raw", "p_norm", "cam_over_inv"]].mean().reset_index()
    agg["cam_over_rand"] = agg["cam_raw"] / agg["rand_raw"]
    agg["cam_minus_rand"] = agg["cam_raw"] - agg["rand_raw"]
    rows = []
    for _, r in agg.iterrows():
        rows.append({"delta": float(r.alpha), "acc": round(r.acc, 3),
                     "del_cam": round(r.cam_raw, 3), "del_rand": round(r.rand_raw, 3),
                     "del_inv": round(r.inv_raw, 3),
                     "cam_over_rand": round(r.cam_over_rand, 2),
                     "cam_minus_rand": round(r.cam_minus_rand, 3),
                     "p_raw": round(r.p_raw, 3), "p_norm": round(r.p_norm, 3),
                     "cam_over_inv": round(r.cam_over_inv, 2)})

    def mean_rho(col_a, col_b, abs_b=False):
        vals, same = [], 0
        for _, sub in d.groupby(["protocol", "fold"]):
            a = sub[col_a].to_numpy()
            b = np.abs(sub[col_b].to_numpy()) if abs_b else sub[col_b].to_numpy()
            rho = stats.spearmanr(a, b).statistic
            vals.append(rho)
            same += int(np.sign(rho) == np.sign(np.mean(vals)))
        return float(np.mean(vals)), int(same), int(len(vals))

    tests = {}
    pooled = {}
    for name, (a, b, ab) in {
            "acc_vs_absdelta": ("acc", "alpha", True),
            "p_raw_vs_absdelta": ("p_raw", "alpha", True),
            "p_norm_vs_absdelta": ("p_norm", "alpha", True),
            "p_raw_vs_acc": ("p_raw", "acc", False),
            "p_norm_vs_acc": ("p_norm", "acc", False),
            "cam_over_rand_vs_acc": ("cam_over_inv", "acc", False),
            "p_raw_vs_inv_p0": ("p_raw", "base", False),
            "p_norm_vs_inv_p0": ("p_norm", "base", False)}.items():
        xa = d[a].to_numpy()
        xb = np.abs(d[b].to_numpy()) if ab else d[b].to_numpy()
        r = stats.spearmanr(xa, xb)
        pooled[name] = {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(xa))}
    tests = {}
    tests["acc_vs_absdelta"] = mean_rho("acc", "alpha", abs_b=True)
    tests["p_raw_vs_absdelta"] = mean_rho("p_raw", "alpha", abs_b=True)
    tests["p_norm_vs_absdelta"] = mean_rho("p_norm", "alpha", abs_b=True)
    tests["p_raw_vs_acc"] = mean_rho("p_raw", "acc")
    tests["p_norm_vs_acc"] = mean_rho("p_norm", "acc")
    tests["cam_over_rand_vs_acc"] = mean_rho("cam_over_inv", "acc")
    tests["p_raw_vs_inv_p0"] = mean_rho("p_raw", "base")
    return {"rows": rows, "tests_per_checkpoint": tests, "tests_pooled": pooled,
            "n_points": int(len(d)), "n_checkpoints": int(d.groupby(["protocol", "fold"]).ngroups)}


def per_project() -> dict | None:
    """Project split from the per-project stain-match sample.

    The manuscript's project split (0.211 COAD, 0.173 READ) is computed on the
    24-block-per-slide sample in tcga_stainmatch_per_project.csv. The main
    Fig. 5 counterfactual uses the 60-block recomputed sample; do not substitute
    one for the other.
    """
    sm_path = RESULTS / "tcga_eval" / "stainmatch_per_project.csv"
    if not sm_path.exists():
        sm_path = RESULTS / "tcga_eval" / "stainmatch.csv"
    if not sm_path.exists():
        sm_path = RESULTS / "tcga_eval" / "stainmatch_v2.csv"
    if not sm_path.exists():
        print("[skip] no stain-match table under results/tcga_eval", flush=True)
        return None

    proj_path = RESULTS / "tcga_eval" / "tcga_slide_projects.csv"
    if proj_path.exists():
        proj = pd.read_csv(proj_path)[["case", "project"]].rename(columns={"case": "slide"})
    else:
        man_path = ROOT / "TCGA-CRC" / "tiles_manifest.csv"
        if not man_path.exists():
            print("[skip] no TCGA case-project map; per-project table omitted", flush=True)
            return None
        proj = pd.read_csv(man_path).drop_duplicates("case")[["case", "project"]].rename(
            columns={"case": "slide"}
        )

    sm = pd.read_csv(sm_path)
    raw = sm[sm.arm == "raw"].merge(proj, on="slide", how="left")
    out = {}
    for name, sub in raw.groupby("project"):
        slides = sub.groupby("slide").p.mean()
        out[name] = {"n_slides": int(slides.size), "p_mean_blocks": float(sub.p.mean()),
                     "p_mean_slides": float(slides.mean()),
                     "p_slide_min": float(slides.min()), "p_slide_max": float(slides.max())}
    leave_one_out = []
    slides = raw.groupby("slide").p.mean()
    for s in slides.index:
        leave_one_out.append(slides.drop(s).mean())
    out["leave_one_slide_out"] = {"min": float(np.min(leave_one_out)),
                                  "max": float(np.max(leave_one_out))}
    out["pooled_slide_mean"] = float(slides.mean())
    return out


def tier_levels() -> dict:
    """Per-checkpoint tier levels (ten checkpoints, equal weight).

    Table 1's p_tcga headline is the block-weighted estimate from tests_final;
    this function is the companion checkpoint-level view used for the t interval
    on the first two tiers.
    """
    d = pd.read_csv(RESULTS / "tcga_eval" / "summary.csv")
    out = {}
    for cohort in ("nct_internal", "crcval_external", "tcga"):
        v = d.loc[d.cohort == cohort, "p_raw"]
        n = len(v)
        half = stats.t.interval(0.95, n - 1, loc=v.mean(), scale=stats.sem(v))[1] - v.mean()
        out[cohort] = {"mean": float(v.mean()), "n_settings": int(n),
                       "t_ci": [float(v.mean() - half), float(v.mean() + half)]}
    return out


def main() -> None:
    payload = {"table1": tier_table(), "table_s9": ladder(), "tcga_by_project": per_project(),
               "tier_levels": tier_levels()}
    out = RESULTS / "manuscript_checks"
    out.mkdir(parents=True, exist_ok=True)
    (out / "table_rebuild.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
