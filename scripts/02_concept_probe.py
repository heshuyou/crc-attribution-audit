"""Step 2: minimal tissue-concept extractor and its class-level validation.

Samples 20 patches per tissue class from NCT-CRC-HE-100K, measures
morphological concepts, tests whether the concepts separate the nine classes,
and renders a quality-control overlay.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, FIGURES, NCT_DIR, RESULTS, SEED, dump_json  # noqa: E402
from concepts import concept_masks, extract_concepts  # noqa: E402

CONCEPT_COLUMNS = [
    "structure_coverage",
    "nuclei_area_fraction",
    "nuclei_count",
    "nuclei_area_mean",
    "nuclei_area_std",
    "stroma_fraction",
    "stain_h_mean",
    "stain_e_mean",
]

SAMPLE_PER_CLASS = 20


def sample_paths() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for cls in CLASSES:
        files = sorted((NCT_DIR / cls).glob("*.tif"))
        idx = rng.choice(len(files), size=min(SAMPLE_PER_CLASS, len(files)), replace=False)
        for i in idx:
            rows.append({"path": str(files[i]), "class": cls})
    return pd.DataFrame(rows)


def main() -> None:
    df = sample_paths()
    records = []
    qc_frames = []
    for i, rec in enumerate(df.to_dict("records")):
        path = rec["path"]
        cls = rec["class"]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        concepts = extract_concepts(rgb)
        concepts["path"] = path
        concepts["class"] = cls
        records.append(concepts)
        if i % 20 == 0 and len(qc_frames) < 9:
            qc_frames.append((cls, rgb.copy()))

    frame = pd.DataFrame(records)
    out_csv = RESULTS / "02_concept_probe_sample.csv"
    frame.to_csv(out_csv, index=False)
    print(f"measured {len(frame)} patches -> {out_csv}", flush=True)

    table = frame.groupby("class")[CONCEPT_COLUMNS].mean().loc[CLASSES]
    print(table.round(3).to_string(), flush=True)
    table.round(4).to_csv(RESULTS / "02_concept_class_means.csv")

    stats_rows = []
    for col in CONCEPT_COLUMNS:
        groups = [frame.loc[frame["class"] == c, col].to_numpy() for c in CLASSES]
        groups = [g for g in groups if len(g) > 1]
        h, p = stats.kruskal(*groups)
        n = sum(len(g) for g in groups)
        k = len(groups)
        eta2 = max(0.0, (h - k + 1) / (n - k)) if n > k else 0.0
        stats_rows.append({"concept": col, "kruskal_h": float(h), "p_value": float(p), "eta_squared": float(eta2)})
    stat_frame = pd.DataFrame(stats_rows).sort_values("eta_squared", ascending=False)
    print(stat_frame.round(4).to_string(index=False), flush=True)

    tissue_classes = [c for c in CLASSES if c != "BACK"]
    tissue_rows = []
    for col in CONCEPT_COLUMNS:
        groups = [frame.loc[frame["class"] == c, col].to_numpy() for c in tissue_classes]
        groups = [g for g in groups if len(g) > 1]
        h, p = stats.kruskal(*groups)
        n = sum(len(g) for g in groups)
        k = len(groups)
        eta2 = max(0.0, (h - k + 1) / (n - k)) if n > k else 0.0
        tissue_rows.append({"concept": col, "kruskal_h": float(h), "p_value": float(p), "eta_squared": float(eta2)})
    tissue_frame = pd.DataFrame(tissue_rows).sort_values("eta_squared", ascending=False)
    print("tissue classes only (BACK excluded):", flush=True)
    print(tissue_frame.round(4).to_string(index=False), flush=True)

    dump_json({"all_classes": stats_rows, "tissue_only": tissue_rows}, RESULTS / "02_concept_stats.json")

    plot_concepts(frame)
    plot_qc(qc_frames)


def plot_concepts(frame: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("structure_coverage", "Structure coverage"),
        ("nuclei_area_fraction", "Nuclei area fraction"),
        ("nuclei_count", "Nuclei count per patch"),
        ("nuclei_area_std", "Nuclei area SD (pleomorphism)"),
        ("stroma_fraction", "Stroma fraction"),
        ("stain_h_mean", "Hematoxylin density"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (col, title) in zip(axes.ravel(), panels):
        data = [frame.loc[frame["class"] == c, col].to_numpy() for c in CLASSES]
        ax.boxplot(data, tick_labels=CLASSES, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#B8CBE4"})
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=45)
    fig.tight_layout()
    path = FIGURES / "02_concept_distributions.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"saved figure {path}", flush=True)


def plot_qc(frames: list[tuple[str, np.ndarray]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(frames)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols * 3, figsize=(cols * 3 * 1.9, rows * 2.2))
    axes = np.atleast_2d(axes)
    for i, (cls, rgb) in enumerate(frames):
        r, c = divmod(i, cols)
        tissue, nuc, stroma = concept_masks(rgb)
        overlay = rgb.copy()
        overlay[stroma] = (0.55 * overlay[stroma] + 0.45 * np.array([0, 200, 0])).astype(np.uint8)
        overlay[nuc] = (0.45 * overlay[nuc] + 0.55 * np.array([220, 30, 30])).astype(np.uint8)
        axes[r, c * 3].imshow(rgb)
        axes[r, c * 3].set_title(cls, fontsize=8)
        axes[r, c * 3 + 1].imshow(nuc, cmap="gray")
        axes[r, c * 3 + 1].set_title("nuclei", fontsize=7)
        axes[r, c * 3 + 2].imshow(overlay)
        axes[r, c * 3 + 2].set_title("overlay", fontsize=7)
        for j in range(3):
            axes[r, c * 3 + j].set_xticks([])
            axes[r, c * 3 + j].set_yticks([])
    for i in range(n, rows * cols):
        r, c = divmod(i, cols)
        for j in range(3):
            axes[r, c * 3 + j].axis("off")
    fig.tight_layout()
    path = FIGURES / "02_concept_qc_overlay.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"saved figure {path}", flush=True)


if __name__ == "__main__":
    main()
