"""Step 11c: five-level stain ladder on both scales.

The three-level probe (11a) showed that the normalised deletion curve inflates
the polarity gap whenever confidence drops. This script re-runs the full five
level ladder with the raw probability retained alongside the normalised one,
so the paper can report both scales instead of choosing one.

Design follows 10a (same external patch frame, same haematoxylin/eosin scaling)
and adds the reversed ordering at every level, so P is defined throughout.

Outputs: results/stain_ladder_raw/{ladder_raw_summary.csv,ladder_raw_tests.json,
         ladder_raw_table.md,ladder_raw_patches.csv}, figures/11c_ladder_scales.png
"""
from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS, CLASSES  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

OUT = RESULTS / "stain_ladder_raw"
FIG = RESULTS / "figures"
LEVELS = tuple(float(v) for v in os.environ.get("LEVELS", "-0.6,-0.3,0,0.3,0.6").split(","))
PROTOCOLS = tuple(os.environ.get("PROTOCOLS", "naive,staingroup").split(","))
FOLDS = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3,4,5").split(","))
PER_CLASS = int(os.environ.get("PER_CLASS", 25))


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
    return float(np.trapz(raw, dx=1.0 / xc.STEPS)), float(np.trapz(raw / max(base, 1e-6), dx=1.0 / xc.STEPS)), base


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ladder = import_module("10a_stain_ladder")
    frame = ladder.external_frame(PER_CLASS)
    print(f"patches per level: {len(frame)}; levels: {LEVELS}", flush=True)

    records = []
    for protocol in PROTOCOLS:
        for fold in FOLDS:
            state = torch.load(RESULTS / f"03_{protocol}_fold{fold}.pt", map_location="cpu")
            model = build_model(len(CLASSES))
            model.load_state_dict(state["model"])
            model.to(device).eval()
            for delta in LEVELS:
                for _, rec in frame.iterrows():
                    img = xc.read_image(rec["path"])
                    if delta != 0:
                        img = xc.hed_shift(img, delta)
                    x = to_tensor(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        pred = int(model(x).argmax(1).item())
                    cam = xc.gradcam(model, x, pred)
                    scores = xc.block_scores(cam)
                    order_cam = np.argsort(-scores)
                    order_inv = np.argsort(scores)
                    rng = np.random.default_rng(abs(hash((rec["path"], delta))) % 2 ** 31)
                    order_rand = rng.permutation(xc.GRID * xc.GRID)
                    row = {"protocol": protocol, "fold": fold, "alpha": delta,
                           "class": rec["class"], "pred": pred,
                           "correct": int(pred == CLASSES.index(rec["class"]))}
                    for name, order in (("cam", order_cam), ("inv", order_inv), ("rand", order_rand)):
                        raw, norm, base = deletion(model, img, order, pred, device)
                        row[f"{name}_raw"] = raw
                        row[f"{name}_norm"] = norm
                        if name == "cam":
                            row["base_prob"] = base
                    records.append(row)
                print(f"  [{protocol} fold{fold}] alpha={delta:+.2f} done", flush=True)

    table = pd.DataFrame(records)
    table.to_csv(OUT / "ladder_raw_patches.csv", index=False)

    level = table.groupby(["protocol", "fold", "alpha"]).agg(
        acc=("correct", "mean"), base=("base_prob", "mean"),
        cam_raw=("cam_raw", "mean"), inv_raw=("inv_raw", "mean"), rand_raw=("rand_raw", "mean"),
        cam_norm=("cam_norm", "mean"), inv_norm=("inv_norm", "mean"), rand_norm=("rand_norm", "mean")
    ).reset_index()
    level["p_raw"] = level["cam_raw"] - level["inv_raw"]
    level["p_norm"] = level["cam_norm"] - level["inv_norm"]
    level["rr_raw"] = level["cam_raw"] / level["rand_raw"].clip(lower=1e-6)
    level["rr_norm"] = level["cam_norm"] / level["rand_norm"].clip(lower=1e-6)
    level["cam_over_inv"] = level["cam_raw"] / level["inv_raw"].clip(lower=1e-6)
    level.to_csv(OUT / "ladder_raw_summary.csv", index=False)

    by_alpha = level.groupby("alpha")[["acc", "base", "cam_raw", "inv_raw", "rand_raw",
                                      "p_raw", "p_norm", "rr_raw", "rr_norm", "cam_over_inv"]].mean()
    from scipy.stats import spearmanr

    def per_setting(x, y):
        rhos = []
        for _, sub in level.groupby(["protocol", "fold"]):
            rhos.append(spearmanr(sub[x], sub[y])[0])
        rhos = np.array(rhos)
        return rhos

    level["absd"] = level["alpha"].abs()
    tests = {
        "n_settings": int(level.groupby(["protocol", "fold"]).ngroups),
        "n_points": int(len(level)),
        "acc_vs_absd": {k: float(v) for k, v in
                        zip(("mean_rho", "same_sign_share"), (per_setting("acc", "absd").mean(),
                                                              np.mean(per_setting("acc", "absd") < 0)))},
        "p_raw_vs_absd": {"mean_rho": float(per_setting("p_raw", "absd").mean()),
                          "share_positive": float(np.mean(per_setting("p_raw", "absd") > 0))},
        "p_norm_vs_absd": {"mean_rho": float(per_setting("p_norm", "absd").mean()),
                           "share_positive": float(np.mean(per_setting("p_norm", "absd") > 0))},
        "p_raw_vs_acc": {"rho": float(spearmanr(level["p_raw"], level["acc"])[0]),
                         "p": float(spearmanr(level["p_raw"], level["acc"])[1])},
        "p_norm_vs_acc": {"rho": float(spearmanr(level["p_norm"], level["acc"])[0]),
                          "p": float(spearmanr(level["p_norm"], level["acc"])[1])},
        "rr_norm_vs_acc": {"rho": float(spearmanr(level["rr_norm"], level["acc"])[0]),
                           "p": float(spearmanr(level["rr_norm"], level["acc"])[1])},
        "p_norm_vs_inv_base": {"rho": float(spearmanr(level["p_norm"], 1.0 / level["base"])[0]),
                               "p": float(spearmanr(level["p_norm"], 1.0 / level["base"])[1])},
        "p_raw_vs_inv_base": {"rho": float(spearmanr(level["p_raw"], 1.0 / level["base"])[0]),
                              "p": float(spearmanr(level["p_raw"], 1.0 / level["base"])[1])},
    }
    with open(OUT / "ladder_raw_tests.json", "w", encoding="utf-8") as fh:
        json.dump(tests, fh, indent=2)

    lines = ["# Stain ladder on raw and normalised scales", "",
             "Same patch frame and stain transform as 10a; 10 checkpoints, 200 patches per "
             "level. Raw = probability retained, normalised = retained divided by the "
             "unperturbed probability (the convention used elsewhere in this project).", "",
             "| delta | accuracy | base p0 | del_CAM raw | del_inv raw | P raw | P norm | "
             "RR norm | cam/inv |",
             "|---|---|---|---|---|---|---|---|---|"]
    for alpha, r in by_alpha.iterrows():
        lines.append(f"| {alpha:+.2f} | {r['acc']:.3f} | {r['base']:.3f} | {r['cam_raw']:.3f} | "
                     f"{r['inv_raw']:.3f} | {r['p_raw']:.3f} | {r['p_norm']:.3f} | "
                     f"{r['rr_norm']:.2f} | {r['cam_over_inv']:.2f} |")
    lines += ["", "## Tests", ""]
    for key in ("acc_vs_absd", "p_raw_vs_absd", "p_norm_vs_absd", "p_raw_vs_acc",
                "p_norm_vs_acc", "rr_norm_vs_acc", "p_norm_vs_inv_base", "p_raw_vs_inv_base"):
        lines.append(f"- {key}: {tests[key]}")
    (OUT / "ladder_raw_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    plot(by_alpha, level)


def plot(by_alpha: pd.DataFrame, level: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(by_alpha.index, by_alpha["acc"], marker="o", color="#4C72B0", label="accuracy")
    axes[0].plot(by_alpha.index, by_alpha["base"], marker="^", color="#8172B2", label="base probability")
    axes[0].set_xlabel("stain imbalance delta")
    axes[0].set_title("Confidence falls away from zero")
    axes[0].legend(fontsize=8)

    axes[1].plot(by_alpha.index, by_alpha["p_raw"], marker="o", color="#C44E52", label="P, raw")
    axes[1].plot(by_alpha.index, by_alpha["p_norm"], marker="s", ls="--", color="#55A868",
                 label="P, normalised")
    axes[1].set_xlabel("stain imbalance delta")
    axes[1].set_title("Normalisation inflates P at low confidence")
    axes[1].legend(fontsize=8)

    axes[2].scatter(level["acc"], level["p_raw"], s=18, color="#C44E52", alpha=0.7, label="raw")
    axes[2].scatter(level["acc"], level["p_norm"], s=18, color="#55A868", alpha=0.7, label="normalised")
    axes[2].set_xlabel("accuracy")
    axes[2].set_ylabel("polarity gap")
    axes[2].set_title("Each point is one checkpoint at one level")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "11c_ladder_scales.png", dpi=170)
    plt.close(fig)
    print(f"saved {FIG / '11c_ladder_scales.png'}")


if __name__ == "__main__":
    main()
