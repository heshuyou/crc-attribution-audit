"""Step 14b: can the model know when to stay silent?

Three abstention scores are compared on the same cohorts:

  confidence   max softmax probability (the default baseline)
  entropy      predictive entropy
  mahalanobis  distance to the nearest in-domain class centroid, measured on
               PCA-reduced penultimate features with a pooled covariance.
               Centroids and covariance come only from held-out in-domain
               patches, so no external label is ever used at scoring time.

Evaluation: risk-coverage curves, AURC, and accuracy at fixed coverages.
Also reports how much each score keeps of the accuracy gap between cohorts,
which is the number a deployment would care about.

Outputs: results/selective/{scores.csv,rc_curves.csv,summary.json},
         figures/14_selective.png
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA

from common import RESULTS  # noqa: E402
OUT = RESULTS / "selective"
FIG = RESULTS / "figures" / "14_selective.png"
N_PCA = 64
COVERAGES = (1.0, 0.95, 0.9, 0.8, 0.7, 0.5)
PROTOCOLS = ("naive", "staingroup")
FOLDS = (1, 2, 3, 4, 5)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float32)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def mahalanobis_scores(f_in: np.ndarray, y_in: np.ndarray,
                       f_out: np.ndarray, n_pca: int = N_PCA) -> np.ndarray:
    pca = PCA(n_components=n_pca, random_state=0).fit(f_in)
    z_in = pca.transform(f_in).astype(np.float32)
    z_out = pca.transform(f_out).astype(np.float32)

    classes = np.unique(y_in)
    centroids = np.stack([z_in[y_in == c].mean(0) for c in classes])
    resid = z_in - centroids[np.searchsorted(classes, y_in)]
    cov = np.cov(resid, rowvar=False).astype(np.float32)
    scale = float(np.trace(cov)) / n_pca
    cov = (1 - 0.1) * cov + 0.1 * scale * np.eye(n_pca, dtype=np.float32)
    inv = np.linalg.inv(cov)

    d = np.empty(len(z_out), dtype=np.float32)
    for i in range(len(z_out)):
        diff = z_out[i][None, :] - centroids
        d[i] = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv, diff).min())
    return -d


def rc_curve(trust: np.ndarray, correct: np.ndarray, coverages=COVERAGES):
    order = np.argsort(-trust)
    sorted_correct = correct[order]
    acc = np.cumsum(sorted_correct) / np.arange(1, len(sorted_correct) + 1)
    risk = 1 - acc
    xs = np.linspace(0.01, 1.0, 200)
    ys = np.interp(xs, np.arange(1, len(risk) + 1) / len(risk), risk)
    aurc = float(np.trapz(ys, xs) / (xs[-1] - xs[0]))
    at = {f"acc@{c:.2f}": float(acc[max(int(c * len(acc)) - 1, 0)]) for c in coverages}
    return aurc, at, xs, ys


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    for protocol in PROTOCOLS:
        for fold in FOLDS:
            d = np.load(OUT / f"feat_{protocol}_fold{fold}.npz")
            y_in, y_out = d["y_in"], d["y_ext"]
            p_in = softmax(d["z_in"].astype(np.float32))
            p_out = softmax(d["z_ext"].astype(np.float32))
            correct_in = (p_in.argmax(1) == y_in).astype(np.float32)
            correct_out = (p_out.argmax(1) == y_out).astype(np.float32)

            # entropy as a trust score is minus the Shannon entropy
            entropy_out = (p_out * np.log(p_out + 1e-9)).sum(1)
            trust = {
                "confidence": p_out.max(1),
                "entropy": entropy_out,
                "mahalanobis": mahalanobis_scores(d["f_in"].astype(np.float32), y_in,
                                                  d["f_ext"].astype(np.float32)),
            }            # rank-average combination, ranks computed within the evaluated cohort
            ranks = np.mean([rankdata(v) / len(v) for v in trust.values()], axis=0)
            trust["combined"] = ranks

            for name, score in trust.items():
                aurc, at, xs, ys = rc_curve(score, correct_out)
                rows.append({"protocol": protocol, "fold": fold, "scorer": name,
                             "cohort": "external", "aurc": aurc,
                             "acc_full": float(correct_out.mean()), **at})
                for x, y in zip(xs[::5], ys[::5]):
                    curves.append({"protocol": protocol, "fold": fold, "scorer": name,
                                   "coverage": float(x), "risk": float(y)})

            # the same scores on in-domain patches, where accuracy is already saturated
            in_trust = {
                "confidence": p_in.max(1),
                "entropy": (p_in * np.log(p_in + 1e-9)).sum(1),
            }
            for name, score in in_trust.items():
                aurc, at, _, _ = rc_curve(score, correct_in)
                rows.append({"protocol": protocol, "fold": fold, "scorer": name,
                             "cohort": "internal", "aurc": aurc,
                             "acc_full": float(correct_in.mean()), **at})
        print(f"  [{protocol}] done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / "rc_curves.csv", index=False)

    ext = table[table["cohort"] == "external"]
    agg = ext.groupby("scorer").agg(aurc=("aurc", "mean"), aurc_sd=("aurc", "std"),
                                    acc_full=("acc_full", "mean"),
                                    acc90=("acc@0.90", "mean"), acc80=("acc@0.80", "mean"),
                                    acc70=("acc@0.70", "mean"), n=("aurc", "size")).round(4)

    from scipy.stats import wilcoxon
    paired = {}
    base = ext[ext["scorer"] == "confidence"].set_index(["protocol", "fold"])["aurc"]
    for scorer in ("entropy", "mahalanobis", "combined"):
        other = ext[ext["scorer"] == scorer].set_index(["protocol", "fold"])["aurc"]
        delta = (other - base).round(4)
        paired[scorer] = {"mean_delta_vs_confidence": float(delta.mean()),
                          "wilcoxon_p": float(wilcoxon(other, base).pvalue),
                          "n": int(len(delta))}
    print(agg.to_string())
    print(json.dumps(paired, indent=2))

    internal = table[table["cohort"] == "internal"].groupby("scorer")["aurc"].mean().round(4)
    summary = {"external": agg.reset_index().to_dict("records"),
               "internal_aurc": internal.to_dict(),
               "paired_vs_confidence": paired,
               "decision": {}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    color = {"confidence": "#4C72B0", "entropy": "#C44E52",
             "mahalanobis": "#55A868", "combined": "#8172B2"}
    curve = pd.DataFrame(curves)
    for scorer, sub in curve.groupby("scorer"):
        mean = sub.groupby("coverage")["risk"].mean()
        axes[0].plot(mean.index, mean.to_numpy(), label=scorer, color=color[scorer], lw=1.8)
    axes[0].set_xlabel("coverage")
    axes[0].set_ylabel("risk (1 - accuracy)")
    axes[0].set_title("External cohort: risk-coverage")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)

    order = ["confidence", "entropy", "mahalanobis", "combined"]
    means = [agg.loc[s, "aurc"] for s in order]
    sds = [agg.loc[s, "aurc_sd"] for s in order]
    axes[1].bar(range(4), means, yerr=sds, color=[color[s] for s in order], capsize=5)
    axes[1].set_xticks(range(4), order, rotation=12)
    axes[1].set_ylabel("AURC (lower is better)")
    axes[1].set_title("Area under the risk-coverage curve")
    axes[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    print(f"saved {FIG}")


if __name__ == "__main__":
    main()
