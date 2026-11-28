# Pipeline

All scripts are stage-numbered. They are intentionally independent processes: each reads the files produced by earlier stages and writes a named result directory, so a run can be resumed, inspected, or partially repeated. `scripts/common.py` defines the root, class order, image size, dataset paths, and result directories.

Run everything from the repository root:

```bash
export PYTHONHASHSEED=0
python scripts/01_data_forensics.py
```

`PYTHONHASHSEED=0` stabilises the per-patch seeds that several raw stages derive from `hash((path, ...))`. Figure and table scripts that read `source_data/` do not need it. Exact bitwise reproduction of a training run is not claimed; see [QA.md](QA.md).

## Stage 0: environment and frozen inputs

```bash
python scripts/00_check_environment.py     # package and dataset preflight
python scripts/00_stage_source_data.py     # optional: restore frozen summaries into results/
```

`00_check_environment.py` does not train anything; it reports missing packages, missing cohort folders, and class counts. `00_stage_source_data.py` copies the small CSV/JSON files in `source_data/` into the `results/` paths expected by the figure scripts.

## Stage 1: split audit

| Script | Purpose | Main outputs |
|---|---|---|
| `01_data_forensics.py` | Per-patch pHash, HED stain statistics, near-duplicate groups, stain clusters, and three five-fold split protocols (`naive`, `dupgroup`, `staingroup`) | `results/patch_features.csv`, `results/patch_groups.csv`, `splits/*_fold*.csv`, `results/01_forensics_summary.json` |

This stage is the evidence for the leakage audit. It is CPU-heavy and parallel; the feature table is cached and reused.

## Stage 2: concept probes

| Script | Purpose |
|---|---|
| `02_concept_probe.py` | Nine stain-structure concepts on the internal cohort; concept-axis separability |
| `02b_concept_external.py` | Same concept extraction on the external cohort |
| `04a_concepts_cohort.py` | Concept distributions by cohort |
| `04b_drift_error.py` | Concept drift versus classification error |

## Stage 3: base classifier and necessity/sufficiency

| Script | Purpose | Main outputs |
|---|---|---|
| `03_train_and_explain.py` | ResNet-50 training, Grad-CAM, insertion/deletion curves, deletion AUC | `results/03_*_fold*.pt`, curves |
| `03e_block_deletion.py` | Block-level deletion grid used by `03f_run_folds.py` and `06a_convnext.py`; imports `tqdm` | `results/03e_block_*.csv`, `results/03e_block_deletion.json` |
| `03f_run_folds.py` | Five folds for `naive` and `staingroup`, per-fold metrics; imports `03e_block_deletion` | `results/folds/*.json` |
| `03g_aggregate.py` | Mean, SD, t-based 95% CI, paired protocol difference | `results/03g_aggregate.json` |
| `03h_calibration.py` | Temperature scaling fitted on the in-domain hold-out; corrected ECE | `results/logits/`, calibration JSON |
| `03b_faithfulness.py` | Matched-size Grad-CAM deletion/insertion on internal and external cohorts | `results/faithfulness/` |
| `03i_faithfulness_full.py` | Full per-patch faithfulness pass with concept masks | `results/faithfulness60/` |
| `03j_aggregate_faithfulness.py` | Cohort-level aggregation of the full pass | `results/03i_summary.csv` |

Smoke test with fewer epochs:

```bash
EPOCHS=2 TRAIN_LIMIT=2000 python scripts/03_train_and_explain.py
```

## Stage 4: attribution family and backbone grid

| Script | Purpose |
|---|---|
| `05a_cam_variants.py` | Grad-CAM vs Grad-CAM++ vs XGrad-CAM vs layer-3 CAM |
| `15a_families.py` | CAM, integrated gradients, and occlusion on the same patches |
| `16a_vit_train.py`, `16b_vit_faithfulness.py` | ViT-B/16 training and integrated-gradients faithfulness |
| `19a_fivefold_backbones.py` | Five folds for ConvNeXt-T and ViT-B/16 |
| `65_vit_cam.py` | Token-space CAM diagnostic |
| `66_convnext_ig.py` | Integrated gradients on ConvNeXt |
| `67_ownclass_null.py` | Own-class null reference for the deletion sweep |
| `68b_swin_train_cam.py` | Swin-T training and CAM |

The family x backbone grid is assembled by `70_table2_grid.py`; the per-fold rows behind it are written by `72_table_s20_grid_folds.py`.

## Stage 5: domain distance, polarity gap, and stain counterfactual

| Script | Purpose |
|---|---|
| `09_dualaxis.py` | Sufficiency and necessity on the same patches |
| `09b_polarity.py` | Defines `P = del_CAM - del_invCAM`; polarity tables |
| `10a_stain_ladder.py`, `10b_probe_acc.py`, `10c_ladder_merge.py` | Controlled H/E stain ladder and merge |
| `11a_abs_deletion.py`, `11b_internal_raw.py`, `11c_ladder_raw.py` | Raw deletion-scale arms and internal ladder |
| `28_ladder_internal.py` | Internal-cohort ladder |
| `13a_fetch_tcga.py`, `13b_tcga_tiles.py` | TCGA slide selection, download, tile extraction |
| `13c_tcga_eval.py`, `13j_final_stats.py` | Three-tier evaluation and final statistics |
| `13e_stain_match.py`, `42_stainmatch_recompute.py` | Stain-matched counterfactual, with independent forward passes per arm |
| `43_stainmatch_ownclass.py` | Matched-arm audit under its own prediction |
| `25_appearance_ablation.py` | Decomposes the stain match into chroma and contrast |
| `27_seed_variance.py`, `27b_seed42_align.py` | Seed-level variance of `P` |
| `62_granularity_budget.py` | Matched ranking granularity and block-budget grid |
| `64_family_ladder.py` | Stain ladder for occlusion and integrated gradients |
| `29_budget_family.py`, `29b_budget_pool600.py` | Sampling budget crossed with family |

The counterfactual numbers used in the manuscript come from `42_stainmatch_recompute.py` and `43_stainmatch_ownclass.py`, not from the earlier `13e` pass.

## Stage 6: selective prediction and metric comparison

| Script | Purpose |
|---|---|
| `14a_selective_features.py` | Deferral features from logits and concept axes |
| `14b_selective_eval.py` | Risk-coverage curves and AURC |
| `14c_explanation_abstention.py` | Explanation-level abstention |
| `17a_metric_compare.py` | P, AOPC, and Sensitivity-n on identical patches |
| `17b_roar.py` | ROAR-style removal |
| `71_metric_ci.py` | Patch-bootstrap intervals for the three metrics |

## Stage 7: tables and figures

| Script | Purpose |
|---|---|
| `07_tables.py`, `07b_asymmetry.py` | Early descriptive tables and asymmetry checks |
| `69_table_numbers.py` | Rebuilds the three-tier rows and the raw-scale ladder table |
| `70_table2_grid.py` | Assembles the family x backbone grid |
| `72_table_s20_grid_folds.py` | Per-fold table behind the grid |
| `45_figures_nature.py` | Main Figures 1-7 at 183 mm, editable PDF, panel-alignment gate |
| `54_graphical_abstract_nature.py` | Graphical abstract |

`45_figures_nature.py` and `54_graphical_abstract_nature.py` optionally import the panel-alignment gate. Set `NATURE_FIGURE_SCRIPTS` to the directory that contains `audit_panel_alignment.py` to enable the gate; otherwise the scripts print a skip message and still export the figures.

## Optional analyses

| Script | Purpose |
|---|---|
| `08a_evidence_concentration.py` | Evidence-concentration regularizer (Path A) |
| `20_foundation_probe.py` | Linear probe on a frozen UNI or timm encoder |

## Environment flags

| Variable | Effect |
|---|---|
| `CRC_XAI_ROOT` | Overrides the repository root used by `common.py` |
| `EPOCHS` | Training epochs for the ResNet baseline (default 10) |
| `TRAIN_LIMIT` | Cap on training patches, for smoke tests (default 0 = all) |
| `NATURE_FIGURE_SCRIPTS` | Directory containing the optional `audit_panel_alignment.py` |
| `CRC_XAI_INSECURE_TLS` | Set to `1` only on a network that resets the GDC TLS handshake; disables curl revocation checking on Windows |

## Reproducibility notes

- Every training script sets Python, NumPy, and Torch seeds through `set_deterministic`; fold scripts reuse the same seed and reuse existing checkpoints.
- Five-fold aggregates report a t-based 95% CI with df = 4; schedule variance is not inferred from a single run.
- Checkpoints are skipped when present, so deleting a checkpoint is the way to force a retrain.
- Result directories are append-oriented; rerunning a stage overwrites only the files that stage owns.
