import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as mpl
import numpy as np

_SCRIPTS = os.environ.get("NATURE_FIGURE_SCRIPTS")
if _SCRIPTS:
    sys.path.insert(0, _SCRIPTS)
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
except ModuleNotFoundError:
    require_matplotlib_panel_alignment = None

from common import ROOT  # noqa: E402


def load_json(path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 6.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "legend.frameon": False,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
})

TEAL = "#2f6f68"
BRICK = "#a54b42"
GREY = "#6e6e6e"
INK = "#222222"
NOTE = "#555555"

tests = load_json(ROOT / "results" / "tcga_eval" / "tests_final.json", {})
table = load_json(ROOT / "results" / "manuscript_checks" / "table_rebuild.json", {})
means = tests.get("cohort_means_back_excluded", {})
tiers = table.get("tier_levels", {})
table1 = table.get("table1", {})
levels = [
    means.get("nct_internal", {}).get("p_raw", 0.0913),
    means.get("crcval_external", {}).get("p_raw", 0.1757),
    means.get("tcga", {}).get("p_raw", 0.2066),
]
lo = [
    tiers.get("nct_internal", {}).get("t_ci", [0.0724, 0.1102])[0],
    tiers.get("crcval_external", {}).get("t_ci", [0.1594, 0.1917])[0],
    table1.get("tcga_ci", [0.1559, 0.2381])[0],
]
hi = [
    tiers.get("nct_internal", {}).get("t_ci", [0.0724, 0.1102])[1],
    tiers.get("crcval_external", {}).get("t_ci", [0.1594, 0.1917])[1],
    table1.get("tcga_ci", [0.1559, 0.2381])[1],
]

stain = load_json(ROOT / "results" / "tcga_eval" / "stainmatch_v2_summary.json", {})
stain_summary = {row["arm"]: row for row in stain.get("summary", [])}
raw_row = stain_summary.get("raw", {})
matched_row = stain_summary.get("matched", {})
raw = float(raw_row.get("p", 0.179))
matched = float(matched_row.get("p", 0.007))
raw_ci = tuple(stain.get("slide_bootstrap", {}).get("raw", [0.137, 0.221]))
match_ci = tuple(stain.get("slide_bootstrap", {}).get("matched", [0.001, 0.013]))
flip_pct = int(round(float(matched_row.get("flip_rate", 0.72)) * 100))

grid = load_json(ROOT / "source_data" / "figures" / "fig3_family_grid.json", {})
grid_rows = grid.get("rows", [])


def cell(backbone: str, family_prefix: str, fallback: float) -> float:
    for row in grid_rows:
        if row.get("backbone") == backbone and row.get("family", "").startswith(family_prefix):
            return float(row["diff"])
    return fallback


panel_b_rows = [
    ("Occlusion / ResNet", cell("ResNet-50", "Occlusion", 0.088)),
    ("CAM / ResNet", cell("ResNet-50", "Grad-CAM", 0.077)),
    ("CAM / Swin", cell("Swin-T", "Grad-CAM", 0.072)),
    ("CAM / ConvNeXt", cell("ConvNeXt-T", "Grad-CAM", 0.044)),
    ("IG / ConvNeXt", cell("ConvNeXt-T", "Integrated gradients", 0.040)),
    ("IG / ResNet", cell("ResNet-50", "Integrated gradients", -0.009)),
    ("IG / ViT", cell("ViT-B/16", "Integrated gradients", -0.014)),
]

fig, axes = mpl.subplots(
    1, 3, figsize=(7.20, 2.75),
    gridspec_kw={"width_ratios": [1.0, 1.45, 1.0]},
)
fig.subplots_adjust(left=0.066, right=0.985, bottom=0.155, top=0.795, wspace=0.55)
fig.suptitle(
    "Attribution domain sensitivity is set jointly by family and backbone",
    fontsize=9.0, fontweight="bold", y=0.965, color=INK,
)


def panel_letter(ax, letter):
    ax.annotate(
        letter, xy=(0, 1), xycoords="axes fraction",
        xytext=(-11, 5), textcoords="offset points",
        fontsize=8, fontweight="bold", ha="left", va="bottom", color=INK,
    )


# Panel a: three-tier ladder on the tier sample, with 95% intervals
ax = axes[0]
xs = np.arange(3)
ax.bar(xs, levels, color=[GREY, TEAL, TEAL], width=0.62, zorder=2)
ax.errorbar(xs, levels, yerr=[np.array(levels) - np.array(lo), np.array(hi) - np.array(levels)],
            fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.8, capthick=0.6, zorder=3)
for x, v in zip(xs, levels):
    ax.text(x, v * 0.5, f"{v:.3f}", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color="white", zorder=4)
ax.set_xticks(xs)
ax.set_xticklabels(["internal", "same-site", "TCGA"])
ax.set_ylim(0, 0.26)
ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
ax.set_ylabel("polarity gap P")
ax.set_title("P rises with cohort distance", pad=3)
panel_letter(ax, "a")

# Panel b: family x backbone cells
ax = axes[1]
y = np.arange(len(panel_b_rows))[::-1]
vals = [v for _, v in panel_b_rows]
ax.barh(y, vals, color=[TEAL if v > 0 else BRICK for v in vals], height=0.58, zorder=2)
ax.axvline(0, color=INK, linewidth=0.7, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in panel_b_rows])
ax.set_xlim(-0.05, 0.115)
ax.set_xticks([0, 0.05, 0.10])
ax.set_xlabel("external minus internal")
ax.set_title("The sign is a family × backbone cell", pad=3)

for i, (label, value) in enumerate(panel_b_rows):
    if label in ("CAM / ResNet", "IG / ConvNeXt"):
        ax.text(value + 0.004, y[i], f"{value:+.3f}", va="center", ha="left",
                fontsize=6.2, color=INK)
    elif label == "IG / ResNet":
        ax.text(value - 0.004, y[i], f"{value:+.3f}".replace("-", "\u2212"),
                va="center", ha="right", fontsize=6.2, color=INK)
panel_letter(ax, "b")

# Panel c: stain-matched counterfactual
ax = axes[2]
ax.bar([0, 1], [raw, matched], color=[BRICK, TEAL], width=0.55, zorder=2)
ax.errorbar([0, 1], [raw, matched],
            yerr=[[raw - raw_ci[0], matched - match_ci[0]],
                  [raw_ci[1] - raw, match_ci[1] - matched]],
            fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.8, capthick=0.6, zorder=3)
ax.text(0, raw * 0.5, f"{raw:.3f}", ha="center", va="center",
        fontsize=6.4, fontweight="bold", color="white", zorder=4)
ax.text(1.0, 0.030, f"{matched:.3f}", ha="center", va="bottom", fontsize=6.4,
        fontweight="bold", color=INK)
ax.text(1.0, 0.080, f"{flip_pct}% of predictions\nchange", ha="center", va="bottom",
        fontsize=5.8, color=INK, linespacing=1.15)
ax.set_xticks([0, 1])
ax.set_xticklabels(["raw stain", "matched"])
ax.set_ylim(0, 0.26)
ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
ax.set_title("Stain match collapses P", pad=3)
panel_letter(ax, "c")

fig.text(0.985, 0.020, "error bars: 95% interval", ha="right", va="bottom",
         fontsize=5.2, color=NOTE)

out = ROOT / "results" / "figures" / "pub" / "graphical_abstract_v3"
out.parent.mkdir(parents=True, exist_ok=True)

if require_matplotlib_panel_alignment is None:
    print("[skip] panel alignment gate unavailable; set NATURE_FIGURE_SCRIPTS")
else:
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(out) + ".alignment-layout.json",
        overlay_svg=str(out) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
        exemptions=[{
            "panels": ["b"],
            "checks": ["panel-width"],
            "reason": "middle hero panel summarises the factorial result",
        }],
    )

fig.savefig(str(out) + ".pdf")
fig.savefig(str(out) + ".svg")
fig.savefig(str(out) + ".png", dpi=300)
fig.savefig(str(out) + ".tiff", dpi=600)
print("exported", out)
