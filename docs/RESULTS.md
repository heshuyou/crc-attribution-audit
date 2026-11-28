# Manuscript item to code map

The table below links each display item to the scripts that produce its inputs and to the frozen file shipped in `source_data/`. The frozen files are the exact inputs used by the final figure build. Figure and table scripts reproduce them exactly; raw training and sampling stages can differ in the last decimal because CUDA reductions and per-run sampling are not bitwise fixed. The frozen copy is what the figures in `figures/` were drawn from.

## Main figures

| Item | Producing scripts | Frozen input |
|---|---|---|
| Fig. 1, sufficiency vs necessity | `03b_faithfulness.py`, `03i_faithfulness_full.py`, `03j_aggregate_faithfulness.py` | `source_data/figures/fig1_sufficiency_necessity.csv` |
| Fig. 2, three-tier cohort comparison | `13c_tcga_eval.py`, `13j_final_stats.py`, `69_table_numbers.py` | `source_data/figures/fig2_three_tiers_tests.json`, `fig2_three_tiers_table.json` |
| Fig. 3, family x backbone grid | `15a_families.py`, `16b_vit_faithfulness.py`, `19a_fivefold_backbones.py`, `65_vit_cam.py`, `66_convnext_ig.py`, `68b_swin_train_cam.py`, `70_table2_grid.py` | `source_data/figures/fig3_family_grid.json`, `fig3_family_summary.json`, `fig3_family_scores.csv` |
| Fig. 4, stain ladder | `10a_stain_ladder.py`, `10c_ladder_merge.py`, `11c_ladder_raw.py`, `28_ladder_internal.py` | `source_data/figures/fig4_ladder_external.csv`, `fig4_ladder_internal.csv` |
| Fig. 5, stain-matched counterfactual | `42_stainmatch_recompute.py`, `43_stainmatch_ownclass.py` | `source_data/figures/fig5_stainmatch.csv`, `fig5_stainmatch_summary.json`, `fig5_ownclass_null.json` |
| Fig. 6, metric comparison | `17a_metric_compare.py`, `17b_roar.py`, `71_metric_ci.py` | `source_data/figures/fig6_metric_compare_summary.json`, `fig6_metric_compare_ci.json` |
| Fig. 7, deferral | `14a_selective_features.py`, `14b_selective_eval.py`, `14c_explanation_abstention.py` | `source_data/figures/fig7_deferral_rc.csv`, `fig7_deferral_scores.csv` |
| Graphical abstract | `54_graphical_abstract_nature.py` | Values from the frozen files above |

## Main tables

| Item | Producing scripts | Frozen input |
|---|---|---|
| Table 1, three-tier rows | `13j_final_stats.py`, `69_table_numbers.py` | `source_data/tables/three_tier_summary.csv`; `source_data/figures/fig2_three_tiers_tests.json` |
| Table 2, family x backbone | `70_table2_grid.py`, `72_table_s20_grid_folds.py` | `source_data/tables/table2_grid.md`, `table_s20_grid_folds.md` |
| Per-fold metrics behind Table 1 | `03f_run_folds.py`, `03g_aggregate.py` | `source_data/folds/*.json` |
| Five-fold secondary backbones | `19a_fivefold_backbones.py` | `source_data/tables/fivefold_backbones.csv` |

## Supplementary tables

| Item | Producing scripts | Frozen input |
|---|---|---|
| S9, raw deletion ladder | `11c_ladder_raw.py`, `69_table_numbers.py` | `source_data/tables/table_s9_rebuild.json`, `table_s9_corr.json` |
| S18, granularity control | `62_granularity_budget.py` | `source_data/tables/table_s18.csv`; `source_data/summaries/family_granularity.json` |
| S19, family ladder | `64_family_ladder.py` | `source_data/tables/table_s19.md`; `source_data/summaries/family_ladder.json` |
| S20, per-fold grid | `72_table_s20_grid_folds.py` | `source_data/tables/table_s20_grid_folds.md` |
| Polarity by setting | `09b_polarity.py` | `source_data/tables/polarity_by_setting.csv` |
| Seed variance | `27_seed_variance.py` | `source_data/summaries/seed_variance.json` |
| Appearance decomposition | `25_appearance_ablation.py` | `source_data/summaries/appearance_ablation.json` |
| Sampling budget | `29_budget_family.py`, `29b_budget_pool600.py` | `source_data/summaries/budget_family.json` |

## Core numbers and where they come from

| Quantity | Code path |
|---|---|
| `P` = 0.091 / 0.176 / 0.207 | `09b_polarity.py` -> `13c_tcga_eval.py` -> `69_table_numbers.py` -> `fig2_three_tiers_tests.json` |
| Family x backbone cells: CAM +0.077 (ResNet), occlusion +0.088 (ResNet), CAM +0.044 (ConvNeXt), CAM +0.072 (Swin), IG -0.009 (ResNet), IG -0.014 (ViT), IG +0.040 (ConvNeXt) | `15a_families.py`, `19a_fivefold_backbones.py`, `66_convnext_ig.py`, `68b_swin_train_cam.py` -> `70_table2_grid.py` |
| Stain match 0.179 -> 0.007 and 72% class change | `42_stainmatch_recompute.py` -> `fig5_stainmatch.csv` and `fig5_stainmatch_summary.json` |
| Own-class null | `43_stainmatch_ownclass.py`, `67_ownclass_null.py` -> `fig5_ownclass_null.json` |
| AOPC and Sensitivity-n | `17a_metric_compare.py` -> `fig6_metric_compare_summary.json` |

## Figure build

```bash
python scripts/00_stage_source_data.py
python scripts/45_figures_nature.py
python scripts/54_graphical_abstract_nature.py
```

`45_figures_nature.py` writes `results/figures/nature_v1/fig1..fig7` in PDF, SVG, PNG, and TIFF, plus the optional panel-alignment reports. `54_graphical_abstract_nature.py` writes the graphical abstract at 183 x 70 mm. The copies in `figures/` are the final PDF and PNG versions delivered with the manuscript.
