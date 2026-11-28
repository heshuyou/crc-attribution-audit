"""Step 13j: final 16-slide statistics for the TCGA tier."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import RESULTS  # noqa: E402
TILES = RESULTS / "tcga_eval" / "tiles.csv"
OUT = RESULTS / "tcga_eval" / "tests_final.json"


def main() -> None:
    data = pd.read_csv(TILES)
    clean = data[data["pred"] != "BACK"]

    means = clean.groupby("cohort")[["p_raw", "p_norm", "prob", "entropy",
                                     "del_cam_raw", "del_inv_raw"]].mean()
    print("BACK-excluded cohort means")
    print(means.round(4))

    setting = clean.groupby(["protocol", "fold", "cohort"])["p_raw"].mean().unstack()
    pairs = {
        "crcval_minus_internal": ("crcval_external", "nct_internal"),
        "tcga_minus_crcval": ("tcga", "crcval_external"),
        "tcga_minus_internal": ("tcga", "nct_internal"),
    }
    stats = {}
    for name, (a, b) in pairs.items():
        diff = setting[a] - setting[b]
        stats[name] = {"mean": round(float(diff.mean()), 4),
                       "ci": [round(float(np.percentile(diff, 2.5)), 4),
                             round(float(np.percentile(diff, 97.5)), 4)],
                       "wilcoxon_p": float(wilcoxon(setting[a], setting[b]).pvalue),
                       "n_settings": int(len(diff))}
    print(json.dumps(stats, indent=2))

    slides = clean[clean["cohort"] == "tcga"].groupby(["protocol", "fold", "slide"]).agg(
        p=("p_raw", "mean"), hema=("hematoxylin", "mean"), eos=("eosin", "mean"),
        prob=("prob", "mean")).reset_index()
    slide_mean = slides.groupby("slide").p.mean()
    rng = np.random.default_rng(42)
    boots = [slide_mean.sample(len(slide_mean), replace=True, random_state=int(s)).mean()
             for s in rng.integers(0, 10 ** 6, 5000)]
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    from scipy.stats import spearmanr
    dev = (np.abs(slides.groupby("slide").hema.mean() - slides.groupby("slide").hema.mean().median())
           + np.abs(slides.groupby("slide").eos.mean() - slides.groupby("slide").eos.mean().median()))
    rho, pval = spearmanr(dev.to_numpy(), slide_mean.to_numpy())
    print(f"slide-level stain rho {rho:+.3f} p {pval:.3f} n {len(slide_mean)}")

    mix = clean.groupby("cohort")["pred"].value_counts(normalize=True).unstack(fill_value=0)
    result = {
        "cohort_means_back_excluded": means.round(4).to_dict("index"),
        "tcga_bootstrap_ci_back_excluded": [round(v, 4) for v in ci],
        "tcga_n_slides": int(len(slide_mean)),
        "pairwise": stats,
        "slide_stain": {"rho": round(float(rho), 4), "p": round(float(pval), 4),
                        "n": int(len(slide_mean))},
        "pred_mix_back_excluded": mix.round(3).to_dict("index"),
        "note": "model-slide correlation rho 0.119 p 0.132 uses 160 non-independent points; "
                "the slide-level value above is the valid one",
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["pred_mix_back_excluded"], indent=2))


if __name__ == "__main__":
    main()
