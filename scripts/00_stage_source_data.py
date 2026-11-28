"""Restore the frozen source data into the results tree used by the scripts.

The repository ships small CSV/JSON summaries under source_data/. The analysis
and figure scripts expect them under results/. This script copies one to the
other without touching any generated checkpoint or figure.

Usage:
    python scripts/00_stage_source_data.py
"""
from __future__ import annotations

import shutil

from common import ROOT  # noqa: E402
SRC = ROOT / "source_data"
DST = ROOT / "results"

PAIRS = [
    ("figures/fig1_sufficiency_necessity.csv", "03i_summary.csv"),
    ("figures/fig2_three_tiers_tests.json", "tcga_eval/tests_final.json"),
    ("figures/fig2_three_tiers_table.json", "manuscript_checks/table_rebuild.json"),
    ("figures/fig3_family_grid.json", "manuscript_checks/table2_grid.json"),
    ("figures/fig3_family_summary.json", "families/family_summary.json"),
    ("figures/fig3_family_scores.csv", "families/family_scores.csv"),
    ("figures/fig4_ladder_external.csv", "stain_ladder_raw/ladder_raw_summary.csv"),
    ("figures/fig4_ladder_internal.csv", "ladder_internal/ladder_internal_summary.csv"),
    ("figures/fig5_stainmatch.csv", "tcga_eval/stainmatch_v2.csv"),
    ("figures/fig5_stainmatch_summary.json", "tcga_eval/stainmatch_v2_summary.json"),
    ("figures/fig5_ownclass_null.json", "tcga_eval/owncls_null_summary.json"),
    ("figures/fig6_metric_compare_summary.json", "metric_compare/summary.json"),
    ("figures/fig6_metric_compare_ci.json", "metric_compare/ci.json"),
    ("figures/fig7_deferral_rc.csv", "selective/rc_curves.csv"),
    ("figures/fig7_deferral_scores.csv", "selective/scores.csv"),
    ("tables/three_tier_summary.csv", "tcga_eval/summary.csv"),
    ("tables/tcga_slide_level.csv", "tcga_eval/slide_level.csv"),
    ("tables/tcga_slide_projects.csv", "tcga_eval/tcga_slide_projects.csv"),
    ("tables/tcga_stainmatch_per_project.csv", "tcga_eval/stainmatch_per_project.csv"),
    ("tables/fivefold_backbones.csv", "backbones5/fivefold.csv"),
    ("tables/table_s18.csv", "family_granularity/table_s18.csv"),
    ("tables/table_s19.md", "family_ladder/table_s19.md"),
    ("tables/table_s20_grid_folds.md", "manuscript_checks/table_s20_grid_folds.md"),
    ("tables/table2_grid.md", "manuscript_checks/table2_grid.md"),
    ("tables/table_s9_rebuild.json", "manuscript_checks/table_s9_rebuild.json"),
    ("tables/table_s9_corr.json", "manuscript_checks/table_s9_corr.json"),
    ("tables/polarity_by_setting.csv", "dualaxis_polarity/polarity_by_setting.csv"),
    ("summaries/seed_variance.json", "seeds/summary.json"),
    ("summaries/appearance_ablation.json", "appearance_ablation/summary.json"),
    ("summaries/budget_family.json", "budget_family/mc_summary.json"),
    ("summaries/family_granularity.json", "family_granularity/summary.json"),
    ("summaries/family_ladder.json", "family_ladder/summary.json"),
    ("summaries/ladder_external_tests.json", "stain_ladder_raw/ladder_raw_tests.json"),
    ("summaries/ladder_internal_tests.json", "ladder_internal/ladder_internal_tests.json"),
    ("summaries/convnext_ig.json", "families/convnext_ig_summary.json"),
    ("summaries/swin_cam.json", "families/swin_cam_summary.json"),
    ("summaries/vit_ig.json", "families/vit_summary.json"),
    ("summaries/selective_exp.json", "selective/exp_summary.json"),
]


def main() -> None:
    copied = 0
    for rel_src, rel_dst in PAIRS:
        src = SRC / rel_src
        dst = DST / rel_dst
        if not src.exists():
            print(f"[missing] {rel_src}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1

    folds = SRC / "folds"
    if folds.is_dir():
        target = DST / "folds"
        target.mkdir(parents=True, exist_ok=True)
        for item in sorted(folds.glob("*.json")):
            shutil.copy2(item, target / item.name)
            copied += 1

    print(f"staged {copied} frozen files under {DST}")


if __name__ == "__main__":
    main()
