# Audit and QA notes

The manuscript is an audit paper, so the checks below are part of the result rather than post-hoc polish. This page records what each check controls and where it lives in the code.

## Split and leakage audit

- `01_data_forensics.py` computes a 64-bit pHash per patch, groups near-duplicates at Hamming distance <= 4 with banded LSH, and builds three five-fold protocols: `naive` (stratified patch split), `dupgroup` (near-duplicate groups kept intact), and `staingroup` (64 stain clusters kept intact).
- The summary reports the fraction of validation patches with a training near-duplicate at thresholds 0, 2, and 4 bits, plus the group-overlap fraction for each grouped protocol.
- The stain clustering uses HED optical densities and structure-masked colour statistics, not raw RGB, so the groups follow preparation appearance rather than class labels.

## Five-fold aggregation

- `03f_run_folds.py` trains one model per fold and protocol and writes per-fold metrics; `03g_aggregate.py` reports the mean, SD, and a t-based 95% CI with df = 4.
- The paired naive-versus-staingroup difference is computed from the same folds. With five folds the paired test is weak, so the interval of the difference is the primary evidence and the Wilcoxon p-value is descriptive.
- Per-fold JSON files are kept in `source_data/folds/`; the figure build reads the aggregate, not the individual checkpoints.
- Training fixes Python, NumPy, and PyTorch seeds. It does not promise bitwise reproducibility: the scripts use cuDNN benchmark mode and CUDA kernels whose reduction order can vary. Re-running a training stage can therefore move a metric in the last printed decimal; the manuscript values are the frozen run in `source_data/`.

## Determinism boundary

- Figure and table scripts that read `source_data/` are deterministic; they do not train and they do not sample new patches.
- `13b_tcga_tiles.py` derives its per-slide tile seed from a SHA-1 digest of the case identifier, not from Python's process-randomised `hash()`, so tile sampling is stable across machines.
- Five raw stages (`11a_abs_deletion.py`, `11c_ladder_raw.py`, `12a_metric_ablation.py`, `13c_tcga_eval.py`, `28_ladder_internal.py`) still derive per-patch seeds from `hash((path, ...))`. Set `PYTHONHASHSEED=0` before running them; this makes those seeds stable for the same Python build. The frozen summaries in `source_data/` are the archived run and remain the reference values.
- Full training and attribution runs require an NVIDIA GPU. The training scripts select `cuda` explicitly; CPU fallback is provided only in `03e_block_deletion.py`, which is used by the fold runner after a checkpoint exists.

## Calibration

- `03h_calibration.py` fits one temperature per fold on the held-out in-domain split by minimising negative log-likelihood, then applies it to both cohorts before recomputing ECE.
- The reason is documented in the script: label smoothing caps confidence near 0.95 and creates an ECE floor of roughly 0.047 even when the model is almost always correct.
- Cached logits are written so the calibration can be rechecked without a forward pass over the cohorts.

## Counterfactual audit

- The first stain-match pass (`13e_stain_match.py`) reused the raw prediction and raw probability in the matched arm. `42_stainmatch_recompute.py` repeats the protocol with an independent forward pass per arm, records the matched arm's own prediction, the probability of that class, and the probability of the raw class, and keeps the deletion ordering fixed on the raw class.
- `43_stainmatch_ownclass.py` repeats the matched arm under the class the model chooses on the matched tile. If `P` still collapses, the collapse is a property of the ordering rather than of sweeping an abandoned class.
- `67_ownclass_null.py` provides the own-class null reference. The manuscript's 0.179 -> 0.007 result uses the recomputed arms, not the earlier `13e` pass.

## Granularity and budget

- `62_granularity_budget.py` quantises every family's ranking to a 7 x 7 grid of 32-pixel superblocks, so the deletion protocol is matched at the coarsest native resolution among CAM, occlusion, and integrated gradients.
- `29_budget_family.py` and `29b_budget_pool600.py` cross the sampling budget with the attribution family using shared draws, so the family contrast is paired at every budget.
- These two controls are the reason the family claim is stated as a cell in a family x backbone grid rather than as a main effect of family.

## Figure QA

The final main figures were built to the following contract:

- 183 mm width, 7 pt body type, editable TrueType text (`pdf.fonttype = 42`), panel letters placed with a fixed physical offset.
- Every rendered PDF glyph at or above 5 pt; the graphical abstract audit reports a minimum of 5.2 pt.
- Multi-panel alignment measured on the final plot-area rectangles at 1.5 pt tolerance; the verdict is PASS and the reports are kept in [docs/figure_qa/](figure_qa/).
- Rendered collision audit (text-text, text-stroke, page clipping) reports 0 FAIL and 0 WARN for the graphical abstract. The seven main figures were built under the same contract; their alignment reports are kept beside the source files in the working directory.
- Final figure files are delivered as PDF and PNG; the working directory also contains SVG and TIFF exports.

`45_figures_nature.py` and `54_graphical_abstract_nature.py` can rerun the alignment gate when `NATURE_FIGURE_SCRIPTS` points to a directory containing `audit_panel_alignment.py`. Without that optional module the scripts still export the figures, but the gate is skipped and the exported alignment JSON is not refreshed.

## Number provenance

Tables 1, 2, S9, S18, S19, and S20 are assembled by scripts that read the frozen stage outputs (`69_table_numbers.py`, `70_table2_grid.py`, `72_table_s20_grid_folds.py`). No table cell is typed by hand. The per-fold rows behind Table 2 are in `source_data/folds/` and `source_data/tables/table_s20_grid_folds.md`.
