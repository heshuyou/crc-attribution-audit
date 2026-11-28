"""Step 2b: concept drift between the training cohort and the external cohort.

Measures the same tissue concepts on NCT-CRC-HE-100K and CRC-VAL-HE-7K and
quantifies how much each concept shifts across cohorts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, FIGURES, NCT_DIR, RESULTS, SEED, VAL_DIR, dump_json  # noqa: E402
from concepts import extract_concepts  # noqa: E402

CONCEPTS = [
    "structure_coverage",
    "nuclei_area_fraction",
    "nuclei_count",
    "nuclei_area_mean",
    "nuclei_area_std",
    "stroma_fraction",
    "stain_h_mean",
    "stain_e_mean",
]

SAMPLE_PER_CLASS = 25


def measure(root: Path) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for cls in CLASSES:
        files = sorted((root / cls).glob("*.tif"))
        if not files:
            continue
        pick = rng.choice(len(files), size=min(SAMPLE_PER_CLASS, len(files)), replace=False)
        for i in pick:
            rgb = cv2.cvtColor(cv2.imread(str(files[i]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            rec = extract_concepts(rgb)
            rec["class"] = cls
            rows.append(rec)
    return pd.DataFrame(rows)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return 0.0
    gt = sum((a[:, None] > b[None, :]).ravel())
    lt = sum((a[:, None] < b[None, :]).ravel())
    return float((gt - lt) / (a.size * b.size))


def main() -> None:
    internal = measure(NCT_DIR)
    external = measure(VAL_DIR)
    internal["cohort"] = "NCT"
    external["cohort"] = "CRC-VAL"
    merged = pd.concat([internal, external], ignore_index=True)
    merged.to_csv(RESULTS / "02b_concept_cohorts.csv", index=False)

    table = merged.groupby(["class", "cohort"])[CONCEPTS].mean().round(4)
    print(table.to_string(), flush=True)
    table.to_csv(RESULTS / "02b_concept_cohort_means.csv")

    drift = []
    for cls in CLASSES:
        for concept in CONCEPTS:
            a = internal.loc[internal["class"] == cls, concept].to_numpy()
            b = external.loc[external["class"] == cls, concept].to_numpy()
            drift.append({
                "class": cls,
                "concept": concept,
                "nct_mean": float(a.mean()) if a.size else None,
                "val_mean": float(b.mean()) if b.size else None,
                "cliffs_delta": cliffs_delta(a, b),
            })
    drift_frame = pd.DataFrame(drift)
    drift_frame.to_csv(RESULTS / "02b_concept_drift.csv", index=False)
    summary = {
        "mean_abs_cliffs_delta": float(drift_frame["cliffs_delta"].abs().mean()),
        "per_concept_mean_abs_delta": drift_frame.groupby("concept")["cliffs_delta"]
        .apply(lambda s: float(s.abs().mean())).round(4).to_dict(),
    }
    dump_json(summary, RESULTS / "02b_concept_drift_summary.json")
    print(summary, flush=True)
    plot(merged)


def plot(merged: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = ["structure_coverage", "nuclei_count", "stroma_fraction", "stain_e_mean"]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 3.8))
    width = 0.38
    x = np.arange(len(CLASSES))
    for ax, concept in zip(axes, panels):
        for offset, cohort, color in ((-width / 2, "NCT", "#4C72B0"), (width / 2, "CRC-VAL", "#DD8452")):
            means = [merged[(merged["class"] == c) & (merged["cohort"] == cohort)][concept].mean()
                     for c in CLASSES]
            ax.bar(x + offset, means, width=width, label=cohort, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(CLASSES, rotation=45, fontsize=8)
        ax.set_title(concept, fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    path = FIGURES / "02b_concept_cohort_comparison.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved figure {path}", flush=True)


if __name__ == "__main__":
    main()
