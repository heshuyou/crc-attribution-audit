"""Build the paper-level tables from the stored results.

Outputs a single markdown file so the numbers quoted in the manuscript can be
copied without re-running any model. Background patches (class BACK) are
excluded from the faithfulness summaries because a glass-only patch cannot be
perturbed into a different decision, which inflates every deletion statistic
toward one.
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import CLASSES, RESULTS

T_CRIT = 2.776
OUT = RESULTS / "manuscript_tables_v1.md"


def ci(values: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(values))
    half = T_CRIT * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return mean - half, mean + half


def fmt(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def table_main() -> str:
    frame = pd.read_csv(RESULTS / "folds_summary.csv")
    delta = pd.read_csv(RESULTS / "folds_delta.csv")
    rows = []
    for metric, label in (("acc_in", "In-domain accuracy"), ("acc_ext", "External accuracy"),
                          ("gap_acc", "Cohort gap (points)"), ("ece_in", "In-domain ECE (raw)"),
                          ("ece_ext", "External ECE (raw)"), ("del_cam", "Deletion AUC Grad-CAM"),
                          ("del_random", "Deletion AUC random")):
        naive = frame[(frame.protocol == "naive") & (frame.metric == metric)].iloc[0]
        group = frame[(frame.protocol == "staingroup") & (frame.metric == metric)].iloc[0]
        d = delta[delta.metric == metric]
        dstr = "—" if d.empty else fmt(d.iloc[0].delta_mean, d.iloc[0].delta_ci_low, d.iloc[0].delta_ci_high)
        rows.append(f"| {label} | {fmt(naive['mean'], naive['ci_low'], naive['ci_high'])} | "
                    f"{fmt(group['mean'], group['ci_low'], group['ci_high'])} | {dstr} |")
    return ("| Metric | naive | stain-grouped | grouped - naive |\n"
            "|---|---|---|---|\n" + "\n".join(rows))


def table_calibration() -> str:
    frame = pd.read_csv(RESULTS / "03h_calibration.csv")
    rows = []
    for protocol, sub in frame.groupby("protocol"):
        vals = {
            "T": sub["temperature"].mean(),
            "ece_in_raw": sub["ece_in_raw"].mean(), "ece_in_cal": sub["ece_in_cal"].mean(),
            "ece_ext_raw": sub["ece_ext_raw"].mean(), "ece_ext_cal": sub["ece_ext_cal"].mean(),
            "conf_ext_raw": sub["conf_ext_raw"].mean(), "conf_ext_cal": sub["conf_ext_cal"].mean(),
            "nll_ext_raw": sub["nll_ext_raw"].mean(), "nll_ext_cal": sub["nll_ext_cal"].mean(),
        }
        rows.append(f"| {protocol} | {vals['T']:.2f} | {vals['ece_in_raw']:.4f} | {vals['ece_in_cal']:.4f} | "
                    f"{vals['ece_ext_raw']:.4f} | {vals['ece_ext_cal']:.4f} | {vals['conf_ext_raw']:.3f} | "
                    f"{vals['conf_ext_cal']:.3f} | {vals['nll_ext_raw']:.3f} | {vals['nll_ext_cal']:.3f} |")
    return ("| Protocol | T | ECE in (raw) | ECE in (scaled) | ECE ext (raw) | ECE ext (scaled) | "
            "conf ext (raw) | conf ext (scaled) | NLL ext (raw) | NLL ext (scaled) |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))


def table_faithfulness() -> str:
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(RESULTS / "faithfulness" / "*.csv")))]
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[frame["class"] != "BACK"]
    keys = ["del_cam_mean", "del_rand_mean", "del_invcam_mean", "del_cam_blur", "del_rand_blur",
            "ins_cam", "ins_rand", "pg_nuclei", "pg_tissue", "cam_mass_tissue", "top1_mass_nuclei"]
    folded = frame.groupby(["protocol", "cohort", "fold"])[keys].mean().reset_index()
    rows = []
    for cohort in ("internal", "external"):
        for protocol in ("naive", "staingroup"):
            sub = folded[(folded.cohort == cohort) & (folded.protocol == protocol)]
            cells = []
            for key in keys:
                lo, hi = ci(sub[key].to_numpy())
                cells.append(f"{sub[key].mean():.3f} [{lo:.3f}, {hi:.3f}]")
            rows.append(f"| {cohort} | {protocol} | " + " | ".join(cells) + " |")
    header = ("| Cohort | Protocol | del CAM | del random | del inv | del CAM (blur) | del random (blur) | "
              "ins CAM | ins random | PG nuclei | PG tissue | CAM mass tissue | top1% nuclei |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    return header + "\n" + "\n".join(rows)


def table_per_class() -> str:
    frames = [pd.read_csv(p) for p in sorted(glob.glob(str(RESULTS / "faithfulness" / "*.csv")))]
    frame = pd.concat(frames, ignore_index=True)
    ext = frame[frame.cohort == "external"]
    rows = []
    for cls in CLASSES:
        sub = ext[ext["class"] == cls]
        rows.append(f"| {cls} | {sub['correct'].mean():.3f} | {sub['del_cam_mean'].mean():.3f} | "
                    f"{sub['del_rand_mean'].mean():.3f} | {sub['pg_nuclei'].mean():.3f} |")
    return ("| Class | External recall | del AUC (CAM) | del AUC (random) | PG nuclei |\n"
            "|---|---|---|---|---|\n" + "\n".join(rows))


def table_drift() -> str:
    report = json.loads((RESULTS / "04b_drift_error.json").read_text(encoding="utf-8"))
    auc = report["drift_error_auc"]
    probe = report["concept_probe"]
    cls = report["class_level"]
    rows = [
        f"| Drift -> error AUC | {auc['auc']:.3f} [{auc['ci_low']:.3f}, {auc['ci_high']:.3f}] |",
        f"| Errors | {report['n_errors']} / {report['n_external']} |",
        f"| Concept probe in-domain (5-fold CV) | {probe['in_domain_cv_balanced_acc']:.3f} |",
        f"| Concept probe out-of-domain | {probe['out_of_domain_balanced_acc']:.3f} |",
        f"| Pixel model out-of-domain | {probe['pixel_model_accuracy']:.3f} |",
        f"| Class-level drift vs recall (rho) | {cls['rho']:.3f} (permutation p = {cls['p_permutation']:.3f}) |",
    ]
    return "| Quantity | Value |\n|---|---|\n" + "\n".join(rows)


def table_ablation() -> str:
    rows = []
    variants = pd.read_csv(RESULTS / "05a_cam_variants.csv")
    for _, row in variants.iterrows():
        rows.append(f"| CAM variant | {row['protocol']} | {row['cohort']} | {row['variant']} | "
                    f"{row['auc']:.3f} | {row['auc_random']:.3f} |")
    path = RESULTS / "06_convnext_metrics.json"
    if path.exists():
        conv = json.loads(path.read_text(encoding="utf-8"))
        for protocol, rec in conv.items():
            rows.append(f"| ConvNeXt-T | {protocol} | external | Grad-CAM L_last | "
                        f"{rec['deletion']['auc_cam']:.3f} | {rec['deletion']['auc_random']:.3f} |")
            rows.append(f"| ConvNeXt-T acc | {protocol} | internal / external | — | "
                        f"{rec['in_domain']['accuracy']:.3f} / {rec['external']['accuracy']:.3f} | — |")
    return ("| Model | Protocol | Cohort | Variant | del AUC | del AUC random |\n"
            "|---|---|---|---|---|---|\n" + "\n".join(rows))


def main() -> None:
    sections = [
        ("Table 1. Data and split audit", "n = 100,000 patches, 9 classes; Hamming<=4 duplicate groups: 0; "
         "leak rate 0.16% (naive) / 0.32% (dup-group) / 0.21% (stain-group); 64 stain clusters, weighted purity 0.606."),
        ("Table 2. Five-fold main results", table_main()),
        ("Table 3. Calibration, raw versus temperature scaled", table_calibration()),
        ("Table 4. Faithfulness on 8 tissue classes (9 classes x 20 patches, five folds)", table_faithfulness()),
        ("Table 5. External behaviour per class", table_per_class()),
        ("Table 6. Concept drift as an error predictor", table_drift()),
        ("Table 7. Ablation: attribution variants and a second backbone", table_ablation()),
    ]
    text = ["# Paper tables v1\n"]
    for title, body in sections:
        text.append(f"## {title}\n\n{body}\n")
    OUT.write_text("\n".join(text), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
