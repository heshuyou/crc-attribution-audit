"""Step 13c: three-tier cohort comparison, NCT -> CRC-VAL -> TCGA.

Tiers: NCT-CRC-HE-100K validation patches (same institution, held-out),
CRC-VAL-HE-7K (same institution, independent patients), and TCGA-COAD/READ
tiles (different institutions, different scanners and stains).

Faithfulness is computed with respect to the predicted class, so the TCGA tier
needs no ground-truth labels. Accuracy, confidence and entropy are reported
wherever labels exist; the TCGA tier is described by confidence and by the
polarity gap only.

Deletion curves are stored on both scales. The slide-level part asks whether,
inside TCGA alone, the polarity gap tracks stain deviation from the NCT
reference.

Outputs: results/tcga_eval/{tiles.csv,summary.csv,slide_level.csv,tests.json},
         figures/13c_tcga.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS, VAL_DIR  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

from common import ROOT  # noqa: E402
TCGA = ROOT / "TCGA-CRC"
OUT = RESULTS / "tcga_eval"
FIG = RESULTS / "figures"
PER_COHORT = int(os.environ.get("PER_COHORT", 200))
SEED = 42
Protocols = tuple(os.environ.get("PROTOCOLS", "naive,staingroup").split(","))
Folds = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3,4,5").split(","))
INSERT_PROTOCOLS = tuple(os.environ.get("INSERT_PROTOCOLS", "naive").split(","))


def sample_internal(per_cohort: int, fold: int) -> pd.DataFrame:
    split = pd.read_csv(ROOT / "splits" / f"naive_fold{fold}.csv")
    split = split[split["role"] == "val"]
    rng = np.random.default_rng(SEED + fold)
    per_class = max(per_cohort // 8, 1)
    rows = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        sub = split[split["class"] == cls]
        idx = rng.choice(len(sub), size=min(per_class, len(sub)), replace=False)
        for _, rec in sub.iloc[idx].iterrows():
            rows.append({"path": rec["path"], "class": cls, "cohort": "nct_internal",
                         "slide": "nct"})
    return pd.DataFrame(rows)


def sample_external(per_cohort: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 99)
    per_class = max(per_cohort // 8, 1)
    rows = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        files = sorted((VAL_DIR / cls).glob("*.tif"))
        idx = rng.choice(len(files), size=min(per_class, len(files)), replace=False)
        for i in idx:
            rows.append({"path": str(files[i]), "class": cls,
                         "cohort": "crcval_external", "slide": "crcval"})
    return pd.DataFrame(rows)


def sample_tcga(per_cohort: int) -> pd.DataFrame:
    frame = pd.read_csv(TCGA / "tiles_manifest.csv")
    rng = np.random.default_rng(SEED + 7)
    per_slide = max(per_cohort // frame["case"].nunique(), 1)
    rows = []
    for case, sub in frame.groupby("case"):
        idx = rng.choice(len(sub), size=min(per_slide, len(sub)), replace=False)
        for _, rec in sub.iloc[idx].iterrows():
            rows.append({"path": rec["path"], "class": "unknown", "cohort": "tcga",
                         "slide": case, "hematoxylin_ref": rec["hematoxylin"],
                         "eosin_ref": rec["eosin"]})
    return pd.DataFrame(rows)


def deletion(model, img, order, cls, device):
    base = xc.prob_of(model, img, cls, device)
    total = xc.GRID * xc.GRID
    raw = []
    for s in range(xc.STEPS + 1):
        n = int(round(total * s / xc.STEPS))
        pert = img.copy()
        if n > 0:
            for idx in order[total - n:]:
                r, c = divmod(int(idx), xc.GRID)
                block = (slice(r * xc.BLOCK, (r + 1) * xc.BLOCK),
                         slice(c * xc.BLOCK, (c + 1) * xc.BLOCK))
                pert[block] = xc.MEAN_FILL
        raw.append(xc.prob_of(model, pert, cls, device))
    raw = np.array(raw)
    return (float(np.trapz(raw, dx=1.0 / xc.STEPS)),
            float(np.trapz(raw / max(base, 1e-6), dx=1.0 / xc.STEPS)), base)


def insertion(model, img, order, cls, device):
    total = xc.GRID * xc.GRID
    base_img = np.repeat(xc.MEAN_FILL[None, :], img.shape[0] * img.shape[1],
                         axis=0).reshape(img.shape)
    values = []
    for s in range(xc.STEPS + 1):
        n = int(round(total * s / xc.STEPS))
        pert = base_img.copy()
        if n > 0:
            for idx in order[:n]:
                r, c = divmod(int(idx), xc.GRID)
                block = (slice(r * xc.BLOCK, (r + 1) * xc.BLOCK),
                         slice(c * xc.BLOCK, (c + 1) * xc.BLOCK))
                pert[block] = img[block]
        values.append(xc.prob_of(model, pert, cls, device))
    return float(np.trapz(np.array(values), dx=1.0 / xc.STEPS))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcga_frame = sample_tcga(PER_COHORT)
    print(f"tcga tiles: {len(tcga_frame)} from {tcga_frame['slide'].nunique()} slides",
          flush=True)

    rows = []
    for protocol in Protocols:
        for fold in Folds:
            state = torch.load(RESULTS / f"03_{protocol}_fold{fold}.pt", map_location="cpu")
            model = build_model(len(CLASSES))
            model.load_state_dict(state["model"])
            model.to(device).eval()
            frames = [sample_internal(PER_COHORT, fold), sample_external(PER_COHORT),
                      tcga_frame]
            with_insert = protocol in INSERT_PROTOCOLS
            for frame in frames:
                for _, rec in frame.iterrows():
                    img = xc.read_image(rec["path"])
                    x = to_tensor(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = model(x)
                    probs = torch.softmax(logits, 1)[0].cpu().numpy()
                    pred = int(probs.argmax())
                    cam = xc.gradcam(model, x, pred)
                    scores = xc.block_scores(cam)
                    order_cam = np.argsort(-scores)
                    order_inv = np.argsort(scores)
                    rng = np.random.default_rng(abs(hash((rec["path"], fold))) % 2 ** 31)
                    order_rand = rng.permutation(xc.GRID * xc.GRID)
                    row = {"protocol": protocol, "fold": fold, "cohort": rec["cohort"],
                           "slide": rec["slide"], "class": rec["class"], "pred": CLASSES[pred],
                           "prob": float(probs[pred]),
                           "entropy": float(-(probs * np.log(probs + 1e-9)).sum()),
                           "correct": (int(pred == CLASSES.index(rec["class"]))
                                       if rec["class"] in CLASSES else np.nan)}
                    for name, order in (("cam", order_cam), ("inv", order_inv),
                                        ("rand", order_rand)):
                        raw, norm, base = deletion(model, img, order, pred, device)
                        row[f"del_{name}_raw"] = raw
                        row[f"del_{name}_norm"] = norm
                        if name == "cam":
                            row["base_prob"] = base
                    if with_insert:
                        row["ins_cam"] = insertion(model, img, order_cam, pred, device)
                        row["ins_rand"] = insertion(model, img, order_rand, pred, device)
                    if "hematoxylin_ref" in rec:
                        row["hematoxylin"] = rec["hematoxylin_ref"]
                        row["eosin"] = rec["eosin_ref"]
                    rows.append(row)
                print(f"  [{protocol} fold{fold}] {frame['cohort'].iloc[0]} done", flush=True)

    table = pd.DataFrame(rows)
    table["p_raw"] = table["del_cam_raw"] - table["del_inv_raw"]
    table["p_norm"] = table["del_cam_norm"] - table["del_inv_norm"]
    table.to_csv(OUT / "tiles.csv", index=False)

    summary = table.groupby(["protocol", "fold", "cohort"]).agg(
        n=("p_raw", "size"), acc=("correct", "mean"), prob=("prob", "mean"),
        entropy=("entropy", "mean"), base=("base_prob", "mean"),
        del_cam_raw=("del_cam_raw", "mean"), del_inv_raw=("del_inv_raw", "mean"),
        del_rand_raw=("del_rand_raw", "mean"),
        del_cam_norm=("del_cam_norm", "mean"), del_inv_norm=("del_inv_norm", "mean"),
        del_rand_norm=("del_rand_norm", "mean"),
        p_raw=("p_raw", "mean"), p_norm=("p_norm", "mean"),
        ins_cam=("ins_cam", "mean"), ins_rand=("ins_rand", "mean")).reset_index()
    summary["rr_norm"] = summary["del_cam_norm"] / summary["del_rand_norm"].clip(lower=1e-6)
    summary.to_csv(OUT / "summary.csv", index=False)

    slides = table[table["cohort"] == "tcga"].groupby(["protocol", "fold", "slide"]).agg(
        n=("p_raw", "size"), prob=("prob", "mean"), p_raw=("p_raw", "mean"),
        p_norm=("p_norm", "mean"), base=("base_prob", "mean"),
        hematoxylin=("hematoxylin", "mean"), eosin=("eosin", "mean")).reset_index()
    slides.to_csv(OUT / "slide_level.csv", index=False)

    cohort_mean = summary.groupby("cohort")[["p_raw", "p_norm", "prob", "entropy",
                                             "del_cam_raw", "del_inv_raw"]].mean()
    rng = np.random.default_rng(SEED)
    slide_means = slides.groupby("slide")["p_raw"].mean()
    boots = [slide_means.sample(len(slide_means), replace=True, random_state=int(s)) .mean()
             for s in rng.integers(0, 10 ** 6, 5000)]
    tcga_ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    from scipy.stats import spearmanr

    stain_dev = np.abs(slides["hematoxylin"] - slides["hematoxylin"].median()) + \
        np.abs(slides["eosin"] - slides["eosin"].median())
    rho_stain, p_stain = spearmanr(stain_dev, slides["p_raw"])
    pred_mix = table.groupby(["cohort"])["pred"].value_counts(normalize=True).unstack(fill_value=0)

    tests = {
        "cohort_means": cohort_mean.round(4).to_dict("index"),
        "tcga_slide_bootstrap_ci": tcga_ci,
        "tcga_n_slides": int(slides["slide"].nunique()),
        "p_vs_stain_deviation": {"rho": float(rho_stain), "p": float(p_stain),
                                 "n": int(len(slides))},
        "predicted_class_mix": pred_mix.round(3).to_dict("index"),
    }
    with open(OUT / "tests.json", "w", encoding="utf-8") as fh:
        json.dump(tests, fh, indent=2, ensure_ascii=False)

    print(json.dumps(tests, indent=2, ensure_ascii=False)[:2000])
    plot(cohort_mean, slides, pred_mix)


def plot(cohort_mean: pd.DataFrame, slides: pd.DataFrame, pred_mix: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    order = ["nct_internal", "crcval_external", "tcga"]
    labels = ["NCT\ninternal", "CRC-VAL\nsame site", "TCGA\ncross-site"]
    x = np.arange(len(order))
    axes[0].bar(x, [cohort_mean.loc[c, "p_raw"] for c in order], color=["#4C72B0", "#C44E52", "#55A868"])
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("polarity gap (raw)")
    axes[0].set_title("Three-tier contrast")
    axes[0].grid(alpha=0.25, axis="y")

    axes[1].scatter(slides["hematoxylin"], slides["p_raw"], s=22, color="#55A868")
    axes[1].set_xlabel("mean haematoxylin in slide")
    axes[1].set_ylabel("polarity gap")
    axes[1].set_title("Within TCGA: P vs stain level")
    axes[1].grid(alpha=0.25)

    mix = pred_mix.reindex(order).fillna(0)
    bottom = np.zeros(len(order))
    colors = plt.cm.tab10(np.linspace(0, 1, mix.shape[1]))
    for idx, cls in enumerate(mix.columns):
        axes[2].bar(x, mix[cls].to_numpy(), bottom=bottom, label=cls, color=colors[idx])
        bottom += mix[cls].to_numpy()
    axes[2].set_xticks(x, labels)
    axes[2].set_ylabel("share of predicted class")
    axes[2].set_title("Shift in what the model calls it")
    axes[2].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "13c_tcga.png", dpi=170)
    plt.close(fig)
    print(f"saved {FIG / '13c_tcga.png'}")


if __name__ == "__main__":
    main()
