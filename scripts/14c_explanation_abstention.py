"""Step 14c: is the explanation itself a usable abstention signal?

For a subsample of both cohorts the polarity gap is computed per patch, and three
trust scores are compared: confidence, minus the polarity gap, and their rank
combination. The point is not to beat confidence outright but to see whether an
explanation-derived number, obtained without any extra head, carries the same
error information as a probability.

Outputs: results/selective/explanation_scores.csv, exp_summary.json,
         figures/14b_explanation_abstention.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS, VAL_DIR  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

from common import ROOT  # noqa: E402
OUT = RESULTS / "selective"
FIG = RESULTS / "figures" / "14b_explanation_abstention.png"
N_IN = 400
N_EXT = 600
COVERAGES = (1.0, 0.95, 0.9, 0.8, 0.7, 0.5)
SEED = 11


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def deletion(model, img, order, cls, device):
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
    return float(np.trapz(np.array(raw), dx=1.0 / xc.STEPS))


def rc_curve(trust: np.ndarray, correct: np.ndarray):
    order = np.argsort(-trust)
    acc = np.cumsum(correct[order]) / np.arange(1, len(correct) + 1)
    risk = 1 - acc
    xs = np.linspace(0.01, 1.0, 200)
    ys = np.interp(xs, np.arange(1, len(risk) + 1) / len(risk), risk)
    aurc = float(np.trapz(ys, xs) / (xs[-1] - xs[0]))
    at = {f"acc@{c:.2f}": float(acc[max(int(c * len(acc)) - 1, 0)]) for c in COVERAGES}
    return aurc, at, xs, ys


def sample_internal(fold: int) -> pd.DataFrame:
    split = pd.read_csv(ROOT / "splits" / f"naive_fold{fold}.csv")
    split = split[split["role"] == "val"]
    rng = np.random.default_rng(SEED + fold)
    per_class = N_IN // len(CLASSES)
    parts = []
    for cls in CLASSES:
        sub = split[split["class"] == cls]
        idx = rng.choice(len(sub), size=min(per_class, len(sub)), replace=False)
        parts.append(sub.iloc[idx])
    frame = pd.concat(parts).reset_index(drop=True)
    return frame.assign(label=frame["class"].map(CLASSES.index))


def sample_external() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    per_class = N_EXT // len(CLASSES)
    rows = []
    for cls in CLASSES:
        files = sorted((VAL_DIR / cls).glob("*.tif"))
        idx = rng.choice(len(files), size=min(per_class, len(files)), replace=False)
        for i in idx:
            rows.append({"path": str(files[i]), "class": cls, "label": CLASSES.index(cls)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext = sample_external()
    rows = []
    for fold in range(1, 6):
        inner = sample_internal(fold)
        state = torch.load(RESULTS / f"03_naive_fold{fold}.pt", map_location="cpu")
        model = build_model(len(CLASSES))
        model.load_state_dict(state["model"])
        model.to(device).eval()
        for cohort, frame in (("internal", inner), ("external", ext)):
            for rec in frame.to_dict("records"):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = softmax(model(x).cpu().numpy())[0]
                pred = int(probs.argmax())
                cam = xc.gradcam(model, x, pred)
                scores = xc.block_scores(cam)
                order_cam = np.argsort(-scores)
                order_inv = np.argsort(scores)
                del_cam = deletion(model, img, order_cam, pred, device)
                del_inv = deletion(model, img, order_inv, pred, device)
                rows.append({"fold": fold, "cohort": cohort, "path": rec["path"],
                             "label": int(rec["label"]), "pred": CLASSES[pred],
                             "correct": int(pred == int(rec["label"])),
                             "prob": float(probs[pred]),
                             "del_cam": del_cam, "del_inv": del_inv,
                             "p": del_cam - del_inv})
            print(f"  [fold{fold}] {cohort} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "explanation_scores.csv", index=False)

    per_setting = []
    curves = []
    for (cohort, fold), sub in table.groupby(["cohort", "fold"]):
        correct = sub["correct"].to_numpy().astype(np.float32)
        trust = {"confidence": sub["prob"].to_numpy(),
                 "polarity": -sub["p"].to_numpy()}
        ranks = np.mean([rankdata(v) / len(v) for v in trust.values()], axis=0)
        trust["combined"] = ranks
        for name, score in trust.items():
            aurc, at, xs, ys = rc_curve(score, correct)
            per_setting.append({"cohort": cohort, "fold": fold, "scorer": name,
                                "aurc": aurc, "acc_full": float(correct.mean()), **at})
            if cohort == "external":
                for x_, y_ in zip(xs[::5], ys[::5]):
                    curves.append({"fold": fold, "scorer": name, "coverage": float(x_), "risk": float(y_)})

    summary_table = pd.DataFrame(per_setting)
    summary_table.to_csv(OUT / "explanation_rc.csv", index=False)
    ext_sum = summary_table[summary_table["cohort"] == "external"].groupby("scorer").agg(
        aurc=("aurc", "mean"), aurc_sd=("aurc", "std"), acc_full=("acc_full", "mean"),
        acc90=("acc@0.90", "mean"), acc80=("acc@0.80", "mean"), acc70=("acc@0.70", "mean")).round(4)

    ext = table[table["cohort"] == "external"]
    auc_p = float(roc_auc_score(1 - ext["correct"], ext["p"]))
    auc_conf = float(roc_auc_score(1 - ext["correct"], -ext["prob"]))
    deltas = {}
    base = summary_table[(summary_table["cohort"] == "external") & (summary_table["scorer"] == "confidence")]["aurc"]
    for scorer in ("polarity", "combined"):
        other = summary_table[(summary_table["cohort"] == "external") & (summary_table["scorer"] == scorer)]["aurc"]
        deltas[scorer] = {"mean_delta": float((other - base).mean()),
                          "wilcoxon_p": float(wilcoxon(other, base).pvalue), "n": int(len(base))}

    print(ext_sum.to_string())
    print(f"error-prediction AUC: polarity {auc_p:.3f}, confidence {auc_conf:.3f}, "
          f"external n={len(ext)}, errors={int((1 - ext['correct']).sum())}")
    print(json.dumps(deltas, indent=2))

    result = {"external": ext_sum.reset_index().to_dict("records"),
              "paired_vs_confidence": deltas,
              "error_auc": {"polarity": auc_p, "confidence": auc_conf},
              "n_external_per_fold": int(N_EXT), "n_internal_per_fold": int(N_IN)}
    (OUT / "exp_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    color = {"confidence": "#4C72B0", "polarity": "#55A868", "combined": "#8172B2"}
    curve = pd.DataFrame(curves)
    for scorer, sub in curve.groupby("scorer"):
        mean = sub.groupby("coverage")["risk"].mean()
        axes[0].plot(mean.index, mean.to_numpy(), label=scorer, color=color[scorer], lw=1.8)
    axes[0].set_xlabel("coverage")
    axes[0].set_ylabel("risk (1 - accuracy)")
    axes[0].set_title("Explanation-only abstention versus confidence")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)

    order = ["confidence", "polarity", "combined"]
    means = [ext_sum.loc[s, "aurc"] for s in order]
    sds = [ext_sum.loc[s, "aurc_sd"] for s in order]
    axes[1].bar(range(3), means, yerr=sds, color=[color[s] for s in order], capsize=5)
    axes[1].set_xticks(range(3), order)
    axes[1].set_ylabel("AURC")
    axes[1].set_title("Area under the risk-coverage curve")
    axes[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    print(f"saved {FIG}")


if __name__ == "__main__":
    main()
