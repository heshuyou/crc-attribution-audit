"""Manuscript figures rebuilt to the Nature-family figure contract.

Every panel keeps the frozen numbers of the previous version; what changes is
the composition: one hero panel per figure, a single restrained palette keyed to
the attribution family, 7 pt type at 183 mm width, panel letters placed with a
fixed physical offset, editable PDF text, and no in-figure title where the
caption already names the panel.

Outputs: results/figures/nature_v1/fig1..fig7 .pdf .png .svg plus alignment and
collision audit reports.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from common import ROOT  # noqa: E402
RES = ROOT / "results"
OUT = RES / "figures" / "nature_v1"

_SCRIPTS = os.environ.get("NATURE_FIGURE_SCRIPTS")
if _SCRIPTS:
    sys.path.insert(0, _SCRIPTS)
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
except ModuleNotFoundError:
    require_matplotlib_panel_alignment = None

INK = "#272727"
NEUTRAL = "#CFCECE"
NEUTRAL_MID = "#767676"
TEAL = "#42949E"
BLUE = "#3775BA"
RED = "#B64342"
SLATE = "#484878"
HAIR = "#D8D8D8"

MM = 1 / 25.4
W_FULL = 183 / 25.4  # 183 mm, Nature double-column width
W_SINGLE = 89 / 25.4  # 89 mm, single-column width
FS = 7.0
FS_TICK = 6.5
FS_PANEL = 8.0


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.bbox": None,
    })


def axes_clean(ax, left: bool = True, ygrid: bool = True) -> None:
    ax.grid(False)
    if ygrid:
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=HAIR, lw=0.5)
        ax.tick_params(axis="y", length=0)
    if not left:
        ax.spines["left"].set_visible(False)


def panel_tag(ax, letter: str, dx: float = -13.5, dy: float = 2.5) -> None:
    from matplotlib.transforms import ScaledTranslation

    offset = ScaledTranslation(dx / 72, dy / 72, ax.figure.dpi_scale_trans)
    ax.text(0.0, 1.0, letter, transform=ax.transAxes + offset,
            fontsize=FS_PANEL, fontweight="bold", ha="left", va="bottom", color=INK)


def save(fig, name: str, panels: list | None = None, exemptions: list | None = None,
         pad: float = 0.55) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=pad)
    options = {}
    if exemptions:
        options["exemptions"] = exemptions
    if require_matplotlib_panel_alignment is None:
        print(f"[skip] panel alignment gate unavailable for {name}")
    else:
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(OUT / f"{name}.alignment.json"),
            overlay_svg=str(OUT / f"{name}.alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=True,
            strict=True,
            **options,
        )
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=600)
    fig.savefig(OUT / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", name)


def dumbbell_panel(ax, rows, cam_col: str, rand_col: str, table: pd.DataFrame,
                   xlim: tuple, xlabel: str, label_cam: bool = True) -> None:
    for i, (cohort, protocol, label) in enumerate(rows):
        y = len(rows) - 1 - i
        cam = table[(table.cohort == cohort) & (table.protocol == protocol)
                    & (table.metric == cam_col)].iloc[0]
        rnd = table[(table.cohort == cohort) & (table.protocol == protocol)
                    & (table.metric == rand_col)].iloc[0]
        ax.plot([rnd.ci_low, rnd.ci_high], [y, y], color=NEUTRAL, lw=1.4, solid_capstyle="butt", zorder=2)
        ax.plot([cam.ci_low, cam.ci_high], [y, y], color=TEAL, lw=1.4, alpha=0.55, zorder=2)
        ax.plot([rnd["mean"], cam["mean"]], [y, y], color=INK, lw=0.6, zorder=3)
        ax.plot(rnd["mean"], y, "o", ms=3.2, mfc="white", mec=NEUTRAL_MID, mew=0.6, zorder=4)
        ax.plot(cam["mean"], y, "o", ms=4.0, color=TEAL, zorder=5)
        if label_cam:
            ax.annotate(f"{cam['mean']:.2f}", (cam["mean"], y), xytext=(0, 4.0),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=FS_TICK, color=TEAL)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.xaxis.set_major_locator(MaxNLocator(4))


def fig1() -> None:
    d = pd.read_csv(RES / "03i_summary.csv")
    rows = [("internal", "naive", "NCT / naive"),
            ("internal", "staingroup", "NCT / grouped"),
            ("external", "naive", "CRC-VAL / naive"),
            ("external", "staingroup", "CRC-VAL / grouped")]
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 62 * MM), sharey=True)
    dumbbell_panel(axes[0], rows, "del_cam_mean", "del_rand_mean", d,
                   (0.30, 0.87), "AUC, most-relevant blocks deleted first")
    dumbbell_panel(axes[1], rows, "ins_cam", "ins_rand", d,
                   (0.28, 0.86), "AUC, most-relevant blocks inserted first")
    for ax, letter in zip(axes, "ab"):
        axes_clean(ax)
        panel_tag(ax, letter)
    axes[0].plot([], [], "o", ms=4.0, color=TEAL, label="Grad-CAM ranking")
    axes[0].plot([], [], "o", ms=3.2, mfc="white", mec=NEUTRAL_MID, mew=0.6, label="Random ranking")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2,
                   handletextpad=0.3, columnspacing=1.6, borderaxespad=0.0)
    save(fig, "fig1_sufficiency_necessity")


def fig2() -> None:
    tests = json.loads((RES / "tcga_eval" / "tests_final.json").read_text(encoding="utf-8"))
    tier = json.loads((RES / "manuscript_checks" / "table_rebuild.json").read_text(encoding="utf-8"))
    means = tests["cohort_means_back_excluded"]
    tl = tier["tier_levels"]
    names = ["NCT", "CRC-VAL", "TCGA"]
    cols = [SLATE, TEAL, RED]
    p_vals = [tl["nct_internal"]["mean"], tl["crcval_external"]["mean"], means["tcga"]["p_raw"]]
    conf = [means["nct_internal"]["prob"], means["crcval_external"]["prob"], means["tcga"]["prob"]]
    ent = [means["nct_internal"]["entropy"], means["crcval_external"]["entropy"], means["tcga"]["entropy"]]
    ci = [tuple(tl["nct_internal"]["t_ci"]), tuple(tl["crcval_external"]["t_ci"]),
          tuple(tests["tcga_bootstrap_ci_back_excluded"])]

    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 58 * MM))
    ax = axes[0]
    axes_clean(ax, ygrid=False)
    ax.bar(range(3), p_vals, color=cols, width=0.52, zorder=3, linewidth=0)
    for i, (lo, hi) in enumerate(ci):
        ax.plot([i, i], [lo, hi], color=INK, lw=0.7, zorder=4)
        ax.plot([i - 0.06, i + 0.06], [lo, lo], color=INK, lw=0.7, zorder=4)
        ax.plot([i - 0.06, i + 0.06], [hi, hi], color=INK, lw=0.7, zorder=4)
        ax.annotate(f"{p_vals[i]:.3f}", (i, hi), xytext=(0, 2.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=FS_TICK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    ax.set_xlim(-0.65, 2.65)
    ax.set_ylim(0, 0.31)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_ylabel("polarity gap P")
    panel_tag(ax, "a")

    label_specs = {
        "b": [((0, 4), "center", "bottom"), ((0, 5), "center", "bottom"), ((6, -6), "left", "top")],
        "c": [((0, 4), "center", "bottom"), ((-6, 6), "right", "bottom"), ((-6, 2), "right", "bottom")],
    }
    for ax, vals, label, letter, ylim, ticks in (
            (axes[1], conf, "confidence", "b", (0.63, 1.03), [0.7, 0.8, 0.9, 1.0]),            (axes[2], ent, "entropy", "c", (0.2, 1.08), [0.2, 0.4, 0.6, 0.8, 1.0])):
        axes_clean(ax, ygrid=False)
        ax.plot(range(3), vals, "-", color=INK, lw=0.7, zorder=2)
        ax.plot(range(3), vals, "o", ms=4.2, mfc="white", mec=INK, mew=0.7, zorder=3)
        for i, value in enumerate(vals):
            offset, ha, va = label_specs[letter][i]
            ax.annotate(f"{value:.3f}", (i, value), xytext=offset, textcoords="offset points",
                        ha=ha, va=va, fontsize=FS_TICK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(names)
        ax.set_xlim(-0.45, 2.55)
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_ylabel(label)
        panel_tag(ax, letter)
    save(fig, "fig2_three_tiers")


def fig3() -> None:
    grid = json.loads((RES / "manuscript_checks" / "table2_grid.json").read_text(encoding="utf-8"))
    rows = grid["rows"]
    family_colour = {"Grad-CAM, layer4": TEAL,
                     "Occlusion, 28 px window, 28 px stride": BLUE,
                     "Integrated gradients, zero baseline, 32 steps": RED}
    family_name = {"Grad-CAM, layer4": "Grad-CAM",
                   "Occlusion, 28 px window, 28 px stride": "Occlusion",
                   "Integrated gradients, zero baseline, 32 steps": "IG"}
    order = ["Grad-CAM, layer4", "Occlusion, 28 px window, 28 px stride",
             "Integrated gradients, zero baseline, 32 steps"]
    backbone_order = {"ResNet-50": 0, "ConvNeXt-T": 1, "Swin-T": 2, "ViT-B/16": 3,
                      "UNI, frozen probe": 4, "Phikon-v2, frozen probe": 5}
    rows.sort(key=lambda r: (backbone_order[r["backbone"]], order.index(r["family"])))

    def short(backbone: str) -> str:
        return (backbone.replace("ResNet-50", "ResNet").replace("ConvNeXt-T", "ConvNeXt")
                .replace("ViT-B/16", "ViT").replace(", frozen probe", " probe"))

    label = [f"{family_name[r['family']]} · {short(r['backbone'])}" for r in rows]

    fig, ax = plt.subplots(figsize=(183 / 25.4, 76 * MM))
    axes_clean(ax, ygrid=False)
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    n = len(rows)
    prev_backbone = rows[0]["backbone"]
    for i, r in enumerate(rows):
        y = n - 1 - i
        if r["backbone"] != prev_backbone:
            ax.axhline(y + 0.5, color=HAIR, lw=0.5, zorder=1)
            prev_backbone = r["backbone"]
        colour = family_colour[r["family"]]
        ax.plot([r["ci"][0], r["ci"][1]], [y, y], color=colour, lw=1.0, alpha=0.40, zorder=2)
        ax.plot(r["diff"], y, "o", ms=4.4, color=colour, zorder=3)
        if r["diff"] >= 0:
            ax.annotate(f"{r['diff']:+.3f}", (r["ci"][1], y), xytext=(3.5, 0),
                        textcoords="offset points", ha="left", va="center",
                        fontsize=FS_TICK, color=colour)
        else:
            ax.annotate(f"{r['diff']:+.3f}", (r["ci"][0], y), xytext=(-3.5, 0),
                        textcoords="offset points", ha="right", va="center",
                        fontsize=FS_TICK, color=colour)
        fold_text = f"{r['folds_positive']}/5" if r["folds_positive"] is not None else "single run"
        ax.text(0.186, y, fold_text, ha="right", va="center", fontsize=FS_TICK, color=NEUTRAL_MID)
    ax.set_yticks(range(n))
    ax.set_yticklabels(label[::-1])
    ax.set_ylim(-0.65, n - 0.35)
    ax.set_xlim(-0.078, 0.192)
    ax.set_xticks([-0.05, 0.0, 0.05, 0.10, 0.15])
    ax.set_xlabel("external minus internal polarity gap")
    ax.text(0.186, n - 0.55, "folds positive", ha="right", va="bottom", fontsize=FS_TICK,
            color=NEUTRAL_MID)
    panel_tag(ax, "a", dx=-13.0, dy=3.5)
    save(fig, "fig3_families")


def fig4() -> None:
    ext = pd.read_csv(RES / "stain_ladder_raw" / "ladder_raw_summary.csv")
    inte = pd.read_csv(RES / "ladder_internal" / "ladder_internal_summary.csv")
    e = ext.groupby("alpha")[["acc", "p_raw"]].mean()
    i = inte.groupby("alpha")[["acc", "p_raw"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 58 * MM), sharex=True)
    for ax, col, ylab, letter in ((axes[0], "acc", "accuracy", "a"),
                                  (axes[1], "p_raw", "polarity gap P", "b")):
        axes_clean(ax)
        specs = ({"offset": (5, 0), "va": "center"}, {"offset": (5, 0), "va": "center"}) if col == "acc" \
            else ({"offset": (5, -3), "va": "top"}, {"offset": (5, 3), "va": "bottom"})
        for (series, colour, name, marker), spec in zip(
                ((e, RED, "CRC-VAL", "o"), (i, SLATE, "NCT", "s")), specs):
            ax.plot(series.index, series[col], "-", color=colour, lw=0.9, zorder=2)
            ax.plot(series.index, series[col], marker, ms=3.4, color=colour, zorder=3)
            ax.annotate(name, (series.index[-1], series[col].iloc[-1]), xytext=spec["offset"],
                        textcoords="offset points", color=colour, fontsize=FS_TICK,
                        va=spec["va"], ha="left")
        ax.set_xlabel("stain imbalance delta")
        ax.set_ylabel(ylab)
        ax.set_xlim(-0.78, 0.78)
        ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        panel_tag(ax, letter)
    axes[1].set_yticks([0.10, 0.15, 0.20, 0.25])
    save(fig, "fig4_ladder")


def fig5() -> None:
    sm = pd.read_csv(RES / "tcga_eval" / "stainmatch_v2.csv")
    nul = json.loads((RES / "tcga_eval" / "owncls_null_summary.json").read_text(encoding="utf-8"))
    slide = sm.groupby(["slide", "arm"])["p"].mean().unstack("arm")
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 60 * MM))

    ax = axes[0]
    axes_clean(ax)
    for _, row in slide.iterrows():
        ax.plot([0, 1], [row["raw"], row["matched"]], color=NEUTRAL_MID, lw=0.5, alpha=0.45, zorder=1)
    ax.plot([0, 1], [slide["raw"].mean(), slide["matched"].mean()], "-", color=RED, lw=1.8, zorder=4)
    ax.plot([0, 1], [slide["raw"].mean(), slide["matched"].mean()], "o", ms=5, color=RED, zorder=5)
    raw_mean = slide["raw"].mean()
    matched_mean = slide["matched"].mean()
    ax.text(-0.12, raw_mean, f"{raw_mean:.3f}", ha="right", va="center", fontsize=FS_TICK, color=RED)
    ax.text(-0.12, matched_mean, f"{matched_mean:.3f}", ha="right", va="center",
            fontsize=FS_TICK, color=RED)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["as acquired", "stain matched"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.02, 0.29)
    ax.set_yticks([0.0, 0.1, 0.2])
    ax.set_ylabel("polarity gap P")
    panel_tag(ax, "a")

    ax = axes[1]
    axes_clean(ax)
    conf = sm.groupby("arm")["conf_own_class"].mean()
    ax.bar([0, 1], [conf["raw"], conf["matched"]], color=[NEUTRAL, TEAL], width=0.5,
           zorder=3, linewidth=0)
    ax.annotate(f"{conf['raw']:.3f}", (0, conf["raw"]), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=FS_TICK)
    ax.annotate(f"{conf['matched']:.3f}\n+{round(conf['matched'], 3) - round(conf['raw'], 3):.3f}",
                (1, conf["matched"]), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=FS_TICK, color=INK,
                linespacing=1.25)
    ax.text(0.5, 1.06, "72% of patches change class", ha="center", va="bottom",
            fontsize=FS_TICK, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["as acquired", "stain matched"])
    ax.set_ylim(0, 1.13)
    ax.set_xlim(-0.55, 1.55)
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.set_ylabel("confidence in own decision")
    panel_tag(ax, "b")

    ax = axes[2]
    axes_clean(ax, ygrid=False)
    ax.axhspan(nul["p_rand_pooled_p05"], nul["p_rand_pooled_p95"], color=NEUTRAL, alpha=0.55, lw=0)
    ax.axhline(0, color=HAIR, lw=0.6, ls=":")
    ax.plot([0, 0], [nul["slide_bootstrap_cam"][0], nul["slide_bootstrap_cam"][1]],
            color=SLATE, lw=1.0, zorder=5)
    ax.plot(0, nul["p_cam_mean"], "o", ms=5, color=SLATE, zorder=6)
    ax.annotate(f"{nul['p_cam_mean']:.3f}", (0, nul["p_cam_mean"]), xytext=(6, 2.5),
                textcoords="offset points", ha="left", va="bottom", fontsize=FS_TICK, color=SLATE)
    ax.text(-0.26, nul["p_rand_pooled_p05"] + 0.0015, "random 5-95%",
            ha="left", va="bottom", fontsize=FS_TICK, color=NEUTRAL_MID)
    ax.set_xlim(-0.28, 0.55)
    ax.set_ylim(-0.030, 0.052)
    ax.set_xticks([])
    ax.set_yticks([0.0, 0.02, 0.04])
    ax.set_ylabel("polarity gap P")
    panel_tag(ax, "c")
    save(fig, "fig5_stainmatch")


def fig6() -> None:
    d = json.loads((RES / "metric_compare" / "summary.json").read_text(encoding="utf-8"))
    ci = json.loads((RES / "metric_compare" / "ci.json").read_text(encoding="utf-8"))
    metrics = [("p", "Polarity gap P", TEAL), ("aopc", "AOPC", BLUE), ("sens_n", "Sensitivity-n", RED)]
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 58 * MM))

    ax = axes[0]
    axes_clean(ax, ygrid=False)
    ax.axvline(0, color=INK, lw=0.7)
    for i, (key, label, colour) in enumerate(metrics):
        y = len(metrics) - 1 - i
        val = d[key]["diff"]
        lo, hi = ci[key]["fold_t_ci"]
        ax.plot([lo, hi], [y, y], color=colour, lw=1.0, alpha=0.45, zorder=2)
        ax.plot([0, val], [y, y], color=colour, lw=1.6, zorder=3)
        ax.plot(val, y, "o", ms=4.4, color=colour, zorder=4)
        ax.annotate(f"{val:+.3f}", (val, y), xytext=(7, 4), textcoords="offset points",
                    ha="left", va="bottom", fontsize=FS_TICK, color=colour)
    ax.set_yticks(range(3))
    ax.set_yticklabels([m[1] for m in metrics][::-1])
    ax.set_xlim(-0.15, 0.115)
    ax.set_ylim(-0.7, 2.45)
    ax.set_xticks([-0.10, -0.05, 0.0, 0.05, 0.10])
    ax.set_xlabel("external minus internal, 95% fold interval")
    panel_tag(ax, "a")

    ax = axes[1]
    axes_clean(ax, ygrid=False)
    ax.axhline(0, color=INK, lw=0.7)
    for i, (key, label, colour) in enumerate(metrics):
        vals = np.array(d[key]["fold_values"])
        offsets = np.linspace(-0.10, 0.10, len(vals))
        ax.plot(i + offsets, vals, "o", ms=3.0, color=colour, alpha=0.9)
        ax.plot([i - 0.26, i + 0.26], [vals.mean()] * 2, color=INK, lw=0.9)
        ax.annotate(f"{d[key]['folds_positive']}/5", (i + 0.29, vals.mean()), xytext=(0, -2.0),
                    textcoords="offset points", ha="left", va="top",
                    fontsize=FS_TICK, color=NEUTRAL_MID)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["P", "AOPC", "Sens-n"])
    ax.set_xlim(-0.5, 2.75)
    ax.set_ylim(-0.16, 0.13)
    ax.set_yticks([-0.15, -0.10, -0.05, 0.0, 0.05, 0.10])
    ax.set_ylabel("external minus internal")
    panel_tag(ax, "b")
    save(fig, "fig6_metric_compare")


def fig7() -> None:
    rc = pd.read_csv(RES / "selective" / "rc_curves.csv")
    scores = pd.read_csv(RES / "selective" / "scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 62 * MM))
    ax = axes[0]
    axes_clean(ax)
    colours = {"confidence": TEAL, "entropy": BLUE, "mahalanobis": NEUTRAL_MID, "combined": INK}
    widths = {"confidence": 1.4, "entropy": 0.7, "mahalanobis": 0.7, "combined": 0.9}
    styles = {"confidence": "-", "entropy": (0, (4, 1.5)), "mahalanobis": (0, (2, 1.5)),
              "combined": "-"}
    labels = {"confidence": "Confidence", "entropy": "Entropy",
              "mahalanobis": "Mahalanobis", "combined": "Rank fusion"}
    for scorer, colour in colours.items():
        sub = rc[rc["scorer"] == scorer]
        mean = sub.groupby("coverage")["risk"].mean()
        ax.plot(mean.index, mean.to_numpy(), color=colour, lw=widths[scorer],
                ls=styles[scorer], label=labels[scorer],
                zorder=4 if scorer in ("confidence", "combined") else 2)
    ax.set_xlabel("coverage")
    ax.set_ylabel("risk, 1 - accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.062)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.02, 0.04, 0.06])
    ax.legend(loc="upper left", ncol=2, handlelength=1.3, columnspacing=1.0,
              handletextpad=0.3, borderaxespad=1.0)
    panel_tag(ax, "a")

    ax = axes[1]
    axes_clean(ax, ygrid=False)
    ax.axvline(0, color=HAIR, lw=0.6, ls=":")
    ext = scores[scores["cohort"] == "external"].groupby("scorer")["aurc"].agg(["mean", "std"])
    order = ["confidence", "entropy", "mahalanobis", "combined"]
    for i, s in enumerate(order):
        y = len(order) - 1 - i
        ax.plot([0, ext.loc[s, "mean"]], [y, y], color=colours[s], lw=0.7)
        ax.plot(ext.loc[s, "mean"], y, "o", ms=4.0, color=colours[s])
        ax.annotate(f"{ext.loc[s, 'mean']:.4f}", (ext.loc[s, "mean"], y), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=FS_TICK, color=colours[s])
    ax.set_yticks(range(4))
    ax.set_yticklabels(["confidence", "entropy", "Mahalanobis", "rank fusion"][::-1])
    ax.set_xlim(0, 0.0145)
    ax.set_xticks([0, 0.005, 0.010])
    ax.set_xlabel("AURC, lower is better")
    panel_tag(ax, "b")
    save(fig, "fig7_deferral")


if __name__ == "__main__":
    setup()
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
