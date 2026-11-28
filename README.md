# Family and backbone jointly set the sign of attribution domain sensitivity

Code, frozen summary data, and final figures for the manuscript:

> He, S., Zhang, D., Jia, N., Wen, S. *Family and backbone jointly set the sign of the domain sensitivity of attribution rankings: a stain-matched counterfactual audit across three colorectal H&E cohorts.* 2026.

The study audits attribution maps for colorectal H&E patch classifiers across three cohorts of increasing domain distance: an internal NCT-CRC-HE-100K hold-out, the same-site CRC-VAL-HE-7K cohort, and TCGA-COAD/READ tiles. The central measurement is the polarity gap `P`, the deleted-area difference between a map's own ranking and its inverse ranking. The audit separates sufficiency (insertion) from necessity (deletion), and treats the sign and size of `P` as the object of study rather than assuming that a saliency map must be faithful.

## What is in this repository

```
scripts/                 stage-ordered analysis code (Python 3.11)
source_data/             frozen figure and table inputs (small CSV/JSON)
figures/                 final manuscript figures and graphical abstract (PDF/PNG)
docs/                    data layout, pipeline, result map, QA notes
```

Headline results reproduced by this code:

- `P` rises across cohort distance: 0.091 (internal) to 0.176 (same-site) to 0.207 (TCGA).
- The sign of the external increment is a family x backbone cell, not a property of a family alone: CAM is positive on ResNet (+0.077), Swin (+0.072), and ConvNeXt (+0.044); integrated gradients is negative on ResNet (-0.009) and ViT (-0.014), but positive on ConvNeXt (+0.040).
- A stain-matched counterfactual collapses `P` from 0.179 to 0.007 and changes the predicted class for 72% of blocks.

## Quick start

Clone or download this repository, then:

```bash
cd crc-attribution-audit
conda create -n crc-xai python=3.11 -y
conda activate crc-xai
pip install -r requirements.txt
```

To regenerate the manuscript figures and the graphical abstract from the frozen summaries, without retraining or downloading cohorts:

```bash
python scripts/00_stage_source_data.py
python scripts/45_figures_nature.py
python scripts/54_graphical_abstract_nature.py
```

To rebuild the manuscript tables from the same frozen summaries:

```bash
python scripts/69_table_numbers.py
python scripts/70_table2_grid.py
python scripts/72_table_s20_grid_folds.py
```

The table builders write to `results/manuscript_checks/` and `results/tcga_eval/`; compare them with `source_data/tables/` if you want a one-to-one check.

For the full analysis, place the cohorts as described in [docs/DATA.md](docs/DATA.md), or point `CRC_XAI_ROOT` at a working directory that contains the datasets, `splits/`, `models/`, and `results/`, then run:

```bash
export PYTHONHASHSEED=0
python scripts/00_check_environment.py
```

`00_check_environment.py` stops with exit code 1 when a cohort is missing. It is therefore not the first step for the figure-only path. Full training and attribution runs require an NVIDIA GPU with a working CUDA build of PyTorch; CPU fallback is not provided for the training scripts.

The full analysis order, environment flags, and the mapping from manuscript items to scripts are in [docs/PIPELINE.md](docs/PIPELINE.md) and [docs/RESULTS.md](docs/RESULTS.md). Upload steps are in [docs/PUBLISH.md](docs/PUBLISH.md).

## Data and checkpoints

- NCT-CRC-HE-100K and CRC-VAL-HE-7K are public research datasets; TCGA slides are public through the GDC Data Portal. See [docs/DATA.md](docs/DATA.md) for access links and the expected directory tree.
- Trained checkpoints are not committed. They are large (about 100-350 MB per model) and are fully reproducible with the training scripts. [docs/DATA.md](docs/DATA.md) lists the expected checkpoint names.
- No patient-identifiable data, no clinical annotations beyond public TCGA metadata, and no private hospital data are included.

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The datasets remain under their original licenses and are not covered by this license. Figures and manuscript text are (c) the authors.

## Citation

If you use this code, please cite the manuscript. A machine-readable entry is provided in [CITATION.cff](CITATION.cff).

## Contact

Corresponding author: Shuang Wen, Department of Pathology, Dalian Friendship Hospital, Dalian, China.
