"""Does concept drift predict failure, and can concepts replace pixel evidence?

Two questions are answered on the same 180+180 patch cohorts:

  1. a per-patch drift score (distance to the in-domain centroid of its class,
     measured in the eight-dimensional standardised concept space) is used to
     predict whether an external patch is misclassified;
  2. a linear probe on the same eight concepts is trained in-domain and tested
     out-of-domain, to see how much of the pixel-level accuracy survives when
     only measurable morphology is available.

Class-level drift is also correlated with class-level recall, with a permutation
test, because nine points cannot support a parametric claim.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CLASSES, IMAGE_SIZE, RESULTS
from three_helpers import build_model, to_tensor

FEATURES = [
    "structure_coverage", "nuclei_area_fraction", "nuclei_count",
    "nuclei_area_mean", "nuclei_area_std", "stroma_fraction",
    "stain_h_mean", "stain_e_mean",
]
BOOTSTRAP = 2000
SEED = 7


def bootstrap_auc(y: np.ndarray, score: np.ndarray, rng) -> tuple[float, float, float]:
    auc = roc_auc_score(y, score)
    values = []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        values.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.quantile(values, [0.025, 0.975])
    return float(auc), float(lo), float(hi)


def model_predictions() -> pd.DataFrame:
    device = torch.device("cpu")
    model = build_model(len(CLASSES))
    state = torch.load(RESULTS / "03_naive_fold1.pt", map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    frame = pd.read_csv(RESULTS / "concepts_external.csv")
    correct, probs = [], []
    with torch.no_grad():
        for rec in frame.to_dict("records"):
            img = cv2.cvtColor(cv2.imread(rec["path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            p = torch.softmax(model(to_tensor(img).unsqueeze(0)), 1)[0].numpy()
            correct.append(int(p.argmax() == rec["label"]))
            probs.append(float(p.max()))
    frame["correct"] = correct
    frame["confidence"] = probs
    return frame


def drift_scores(inner: pd.DataFrame, outer: pd.DataFrame) -> np.ndarray:
    mu, sd = inner[FEATURES].mean(), inner[FEATURES].std(ddof=0).replace(0, 1)
    z_inner = (inner[FEATURES] - mu) / sd
    z_outer = (outer[FEATURES] - mu) / sd
    centroids = {cls: z_inner[inner["class"] == cls].mean().to_numpy() for cls in CLASSES}
    return np.array([
        float(np.sqrt(np.mean((z_outer.iloc[i].to_numpy() - centroids[cls]) ** 2)))
        for i, cls in enumerate(outer["class"])
    ])


def main() -> None:
    rng = np.random.default_rng(SEED)
    inner = pd.read_csv(RESULTS / "concepts_internal.csv")
    outer = model_predictions()
    outer["drift"] = drift_scores(inner, outer)

    y_err = (1 - outer["correct"]).to_numpy()
    auc, lo, hi = bootstrap_auc(y_err, outer["drift"].to_numpy(), rng)
    print(f"drift -> error AUC = {auc:.3f} [{lo:.3f}, {hi:.3f}] (n={len(outer)}, errors={int(y_err.sum())})")

    correct = outer["correct"].to_numpy().astype(bool)
    tests = {}
    for key in ("drift", "confidence"):
        a = outer.loc[correct, key].to_numpy()
        b = outer.loc[~correct, key].to_numpy()
        if len(b) > 2:
            u = stats.mannwhitneyu(a, b, alternative="two-sided")
            tests[key] = {"u": float(u.statistic), "p": float(u.pvalue),
                          "median_correct": float(np.median(a)), "median_error": float(np.median(b))}

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, multi_class="multinomial"))
    probe.fit(inner[FEATURES].to_numpy(), inner["label"].to_numpy())
    pred_ext = probe.predict(outer[FEATURES].to_numpy())
    probe_ext = float(balanced_accuracy_score(outer["label"], pred_ext))
    cv = cross_val_score(probe, inner[FEATURES].to_numpy(), inner["label"].to_numpy(),
                         cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="balanced_accuracy")
    print(f"concept probe: in-domain CV {cv.mean():.3f}, out-of-domain balanced acc {probe_ext:.3f} "
          f"(pixel model {outer['correct'].mean():.3f})")

    per_class = outer.groupby("class").agg(
        drift=("drift", "mean"), recall=("correct", "mean"), n=("correct", "size")
    ).reindex(CLASSES)
    rho, p_rho = stats.spearmanr(per_class["drift"], per_class["recall"])
    perm = []
    recall = per_class["recall"].to_numpy()
    drift = per_class["drift"].to_numpy()
    for _ in range(5000):
        perm.append(stats.spearmanr(drift, rng.permutation(recall)).correlation)
    p_perm = float(np.mean(np.abs(perm) >= abs(rho)))
    print(f"class-level drift vs recall: rho={rho:.3f}, asymptotic p={p_rho:.3f}, permutation p={p_perm:.3f}")

    report = {
        "n_external": int(len(outer)),
        "n_errors": int(y_err.sum()),
        "drift_error_auc": {"auc": auc, "ci_low": lo, "ci_high": hi},
        "group_tests": tests,
        "concept_probe": {"in_domain_cv_balanced_acc": float(cv.mean()),
                          "out_of_domain_balanced_acc": probe_ext,
                          "pixel_model_accuracy": float(outer["correct"].mean())},
        "class_level": {"rho": float(rho), "p_asymptotic": float(p_rho), "p_permutation": p_perm,
                        "table": per_class.reset_index().to_dict("records")},
    }
    (RESULTS / "04b_drift_error.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    outer.to_csv(RESULTS / "04b_external_scores.csv", index=False)
    per_class.to_csv(RESULTS / "04b_class_drift.csv")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    ax.scatter(per_class["drift"], per_class["recall"], s=40, color="#4C72B0")
    for cls, row in per_class.iterrows():
        ax.annotate(cls, (row["drift"], row["recall"]), fontsize=8, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_xlabel("mean concept drift (standardised L2 to class centroid)")
    ax.set_ylabel("external recall")
    ax.set_title(f"Class level: rho={rho:.2f}, permutation p={p_perm:.2f}", fontsize=10)
    ax.grid(alpha=0.25)

    ax = axes[1]
    for label, mask, color in (("correct", correct, "#55A868"), ("misclassified", ~correct, "#C44E52")):
        if mask.sum() > 0:
            ax.hist(outer.loc[mask, "drift"], bins=20, alpha=0.6, color=color, label=f"{label} (n={int(mask.sum())})")
    ax.set_xlabel("concept drift score")
    ax.set_ylabel("patches")
    ax.set_title(f"Drift vs error AUC = {auc:.2f} [{lo:.2f}, {hi:.2f}]", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = RESULTS / "figures" / "04b_drift_error.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
