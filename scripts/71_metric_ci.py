"""Step 71: intervals for the three faithfulness quantities on one sample.

Table S13 reports P, AOPC and Sensitivity-n on identical patches but only P
carried an interval. This script resamples patches within each cohort
(independent cohorts, 2000 draws) for all three, so the forest panel of Fig 6
can put the same interval on every row.

Outputs: results/metric_compare/ci.json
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
RES = ROOT / "results"


def main() -> None:
    d = pd.read_csv(RES / "metric_compare" / "metric_compare.csv")
    rng = np.random.default_rng(7)
    out = {}
    for metric in ("p", "aopc", "sens_n"):
        internal = d.loc[d.cohort == "internal", metric].to_numpy()
        external = d.loc[d.cohort == "external", metric].to_numpy()
        boots = np.array([rng.choice(external, len(external)).mean()
                          - rng.choice(internal, len(internal)).mean() for _ in range(2000)])
        out[metric] = {"diff": float(external.mean() - internal.mean()),
                       "patch_ci": [float(np.percentile(boots, 2.5)),
                                    float(np.percentile(boots, 97.5)),
                                    ],
                       "internal": float(internal.mean()), "external": float(external.mean()),
                       "n_internal": int(len(internal)), "n_external": int(len(external))}
        per_fold = d.groupby(["cohort", "fold"])[metric].mean().unstack("cohort")
        diff = per_fold["external"] - per_fold["internal"]
        tci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
        out[metric]["fold_t_ci"] = [float(tci[0]), float(tci[1])]
        out[metric]["folds_positive"] = int((diff > 0).sum())
    (RES / "metric_compare" / "ci.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
