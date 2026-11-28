"""Step 72: per-fold table for the seven grid cells and two frozen-probe checks.

Table 2 reports nine rows. This script writes the folds behind them, one row per
cell, so a reader can check every mean against its five values without rerunning
anything. Rows come from the frozen score files and the frozen summaries only.

Outputs: results/manuscript_checks/table_s20_grid_folds.md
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
FAM = RES / "families"
OUT = RES / "manuscript_checks"


def fold_means(path: Path, family: str | None = None) -> dict:
    d = pd.read_csv(path)
    if family is not None:
        d = d[d["family"] == family]
    m = d.groupby(["cohort", "fold"]).p.mean().unstack("cohort")
    return {"internal": [float(v) for v in m["internal"]], "external": [float(v) for v in m["external"]],
            "folds": [int(i) for i in m.index]}


def fivefold_summary(path: Path) -> dict:
    d = pd.read_csv(path)
    out = {}
    for backbone in ("convnext", "vit"):
        sub = d[d["backbone"] == backbone]
        m = sub.groupby(["cohort", "fold"]).p.mean().unstack("cohort")
        internal = [float(v) for v in m["internal"]]
        external = [float(v) for v in m["external"]]
        diff = [e - i for i, e in zip(internal, external)]
        out[backbone] = {
            "p_internal": float(np.mean(internal)),
            "p_external": float(np.mean(external)),
            "diff": float(np.mean(diff)),
            "fold_values": [float(x) for x in diff],
            "folds_positive": int(np.sum(np.array(diff) > 0)),
        }
    return out


def summary_cell(name: str, family: str, backbone: str, d: dict, interval: str) -> dict:
    return {"cell": name, "backbone": backbone, "family": family,
            "p_internal": d["p_internal"], "p_external": d["p_external"], "diff": d["diff"],
            "ci": d["ci"], "folds_positive": d["folds_positive"], "interval": interval}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cells = []
    fam = fold_means(FAM / "family_scores.csv")
    fs = json.loads((FAM / "family_summary.json").read_text(encoding="utf-8"))["contrast"]
    for key, label in (("gradcam", "Grad-CAM, layer4"), ("occlusion", "Occlusion, 28 px window"),
                       ("ig", "Integrated gradients, 32 steps")):
        s = fs[key]
        one = fold_means(FAM / "family_scores.csv", key)
        cells.append({"cell": "ResNet-50 x " + label, "backbone": "ResNet-50", "family": label,
                      "internal": one["internal"], "external": one["external"],
                      "p_internal": float(np.mean(one["internal"])),
                      "p_external": float(np.mean(one["external"])),
                      "diff": s["external_minus_internal"],
                      "ci": [s["ci_low"], s["ci_high"]], "folds_positive": int(np.sum(
                          np.array(one["external"]) - np.array(one["internal"]) > 0)),
                      "interval": "patch bootstrap"})

    five_path = RES / "backbones5" / "summary.json"
    if five_path.exists():
        five = json.loads(five_path.read_text(encoding="utf-8"))
    else:
        five = fivefold_summary(ROOT / "source_data" / "tables" / "fivefold_backbones.csv")
    for key, label in (("convnext", "Grad-CAM"), ("vit", "Integrated gradients")):
        v = five[key]
        vals = np.array(v["fold_values"], dtype=float)
        tci = stats.t.interval(0.95, len(vals) - 1, loc=vals.mean(), scale=stats.sem(vals))
        cells.append({"cell": ("ConvNeXt-T" if key == "convnext" else "ViT-B/16") + " x " + label,
                      "backbone": "ConvNeXt-T" if key == "convnext" else "ViT-B/16", "family": label,
                      "internal": None, "external": None, "fold_values": [float(x) for x in vals],
                      "p_internal": v["p_internal"], "p_external": v["p_external"],
                      "diff": v["diff"], "ci": [float(tci[0]), float(tci[1])],
                      "folds_positive": v["folds_positive"], "interval": "fold t"})

    cni_path = FAM / "convnext_ig_summary.json"
    if not cni_path.exists():
        cni_path = ROOT / "source_data" / "summaries" / "convnext_ig.json"
    cni = json.loads(cni_path.read_text(encoding="utf-8"))
    cni_scores = FAM / "convnext_ig_scores.csv"
    if cni_scores.exists():
        cni_folds = fold_means(cni_scores)
        cni_internal, cni_external = cni_folds["internal"], cni_folds["external"]
        cni_fold_values = [float(e - i) for i, e in zip(cni_internal, cni_external)]
    else:
        cni_internal, cni_external = None, None
        cni_fold_values = [float(x) for x in cni["fold_values"]]
    cells.append({"cell": "ConvNeXt-T x Integrated gradients", "backbone": "ConvNeXt-T",
                  "family": "Integrated gradients", "internal": cni_internal,
                  "external": cni_external, "fold_values": cni_fold_values,
                  "p_internal": cni["p_internal"],
                  "p_external": cni["p_external"], "diff": cni["diff"], "ci": cni["ci"],
                  "folds_positive": cni["folds_positive"], "interval": "fold t"})

    swin_path = FAM / "swin_cam_summary.json"
    if not swin_path.exists():
        swin_path = ROOT / "source_data" / "summaries" / "swin_cam.json"
    if swin_path.exists():
        sw = json.loads(swin_path.read_text(encoding="utf-8"))
        swin_scores = FAM / "swin_cam_scores.csv"
        if swin_scores.exists():
            sf = fold_means(swin_scores)
            swin_internal, swin_external = sf["internal"], sf["external"]
            swin_fold_values = [float(e - i) for i, e in zip(swin_internal, swin_external)]
        else:
            swin_internal, swin_external = None, None
            swin_fold_values = [float(x) for x in sw["fold_values"]]
        cells.append({"cell": "Swin-T x Grad-CAM", "backbone": "Swin-T", "family": "Grad-CAM",
                      "internal": swin_internal, "external": swin_external,
                      "fold_values": swin_fold_values,
                      "p_internal": sw["p_internal"], "p_external": sw["p_external"],
                      "diff": sw["diff"], "ci": sw["ci"], "folds_positive": sw["folds_positive"],
                      "interval": "fold t"})

    for path, name in (("foundation_probe/summary.json", "UNI probe"),
                       ("foundation_probe_phikon_v2/summary.json", "Phikon-v2 probe")):
        probe_path = RES / path
        if probe_path.exists():
            d = json.loads(probe_path.read_text(encoding="utf-8"))
            c = d["contrast_ext_minus_int"]
            p_internal = d["internal"]["p"]
            p_external = d["external"]["p"]
            diff = c["value"]
            ci = [c["ci_low"], c["ci_high"]]
        else:
            frozen = json.loads((ROOT / "source_data" / "figures" / "fig3_family_grid.json").read_text(
                encoding="utf-8"
            ))
            row = next(r for r in frozen["rows"] if r["backbone"] == ("UNI, frozen probe" if name == "UNI probe"
                                                                     else "Phikon-v2, frozen probe"))
            p_internal = row["p_internal"]
            p_external = row["p_external"]
            diff = row["diff"]
            ci = row["ci"]
        cells.append({"cell": name + " x Integrated gradients", "backbone": name,
                      "family": "Integrated gradients", "internal": None, "external": None,
                      "p_internal": p_internal, "p_external": p_external,
                      "diff": diff, "ci": ci,
                      "folds_positive": None, "interval": "single fold, indicative"})

    lines = ["| Cell | P internal | P external | Ext. - int. | 95% CI | Folds positive | Per-fold values |",
             "|---|---|---|---|---|---|---|"]
    for c in cells:
        ci = "[" + ", ".join(f"{x:+.3f}" for x in c["ci"]) + "]" if c.get("ci") else "-"
        folds = ", ".join(f"{v:+.3f}" for v in c.get("fold_values", []))
        if not folds and c.get("internal") and c.get("external"):
            folds = ", ".join(f"{e - i:+.3f}" for i, e in zip(c["internal"], c["external"]))
        fp = f"{c['folds_positive']}/5" if c.get("folds_positive") is not None else "single fold"
        lines.append(f"| {c['cell']} | {c['p_internal']:.3f} | {c['p_external']:.3f} | "
                     f"{c['diff']:+.3f} | {ci} | {fp} | {folds} |")
    (OUT / "table_s20_grid_folds.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "table_s20_grid_folds.json").write_text(json.dumps(cells, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
