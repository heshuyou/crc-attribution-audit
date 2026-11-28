# Data layout and access

The repository never redistributes images or model weights. `scripts/common.py` resolves the root as `CRC_XAI_ROOT` when that environment variable is set, and otherwise as the parent of `scripts/`. A working directory that contains the items below is therefore enough to run the pipeline.

## Expected tree

```
crc-attribution-audit/
├── NCT-CRC-HE-100K/
│   ├── ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
├── CRC-VAL-HE-7K/
│   ├── ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
├── TCGA-CRC/
│   ├── manifest.csv                 # written by scripts/13a_fetch_tcga.py
│   ├── slides/*.svs                 # diagnostic slides
│   ├── tiles/<case>/<case>_<i>.png  # written by scripts/13b_tcga_tiles.py
│   └── tiles_manifest.csv
├── models/
│   └── UNI/pytorch_model.bin        # optional foundation-model probe
├── splits/                          # written by scripts/01_data_forensics.py
└── results/                          # written by the analysis stages
```

`NCT-CRC-HE-100K`, `CRC-VAL-HE-7K`, `TCGA-CRC/`, `models/`, `splits/`, and `results/` are ignored by git.

## Cohort 1: NCT-CRC-HE-100K

Nine tissue classes (ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM), 100,000 patches at 224 x 224 px, 0.5 um/pixel. Public release:

- Kather et al., *Predicting survival from colorectal cancer histology slides using deep learning*, and the NCT-CRC-HE-100K collection: https://zenodo.org/records/1214456

The split audit in `scripts/01_data_forensics.py` expects the class folders directly under `NCT-CRC-HE-100K/`.

## Cohort 2: CRC-VAL-HE-7K

7,180 patches from 50 patients, same nine classes and the same source institution. It is distributed with the NCT collection at the same Zenodo record. Place the class folders directly under `CRC-VAL-HE-7K/`.

## Cohort 3: TCGA-COAD and TCGA-READ

Diagnostic whole-slide images from the Genomic Data Commons:

- GDC Data Portal: https://portal.gdc.cancer.gov/
- The selection used here is 16 diagnostic slides (eight per project, one per patient, 0.15-0.9 GB each), fetched by `scripts/13a_fetch_tcga.py` through the GDC API.
- `scripts/13b_tcga_tiles.py` extracts 0.5 um/pixel tissue tiles and writes `TCGA-CRC/tiles_manifest.csv`.

TCGA data are public but subject to the GDC data-use terms. No derived patient-level clinical table is included beyond the public slide metadata used for the audit. `source_data/tables/tcga_slide_projects.csv` contains only the 16 public case identifiers and their project label (`TCGA-COAD` or `TCGA-READ`); it replaces the full tile manifest, whose `path` column points at local absolute paths.

## Optional foundation-model probe

`scripts/20_foundation_probe.py` uses a local UNI checkpoint when present, and otherwise falls back to a timm encoder. The local path is `models/UNI/pytorch_model.bin`.

- UNI: https://huggingface.co/MahmoodLab/UNI (gated model; accept the license on Hugging Face before downloading).

## Checkpoints produced by the pipeline

Checkpoints are not committed. The main expected names are:

```
results/03_naive_fold{1..5}.pt
results/03_staingroup_fold{1..5}.pt
results/06_convnext_naive_fold1.pt
results/06_convnext_staingroup_fold1.pt
results/16_vit_naive_fold{k}.pt
results/19_convnext_naive_fold{k}.pt
results/19_vit_naive_fold{k}.pt
results/27_resnet_seed{s}_naive_fold1.pt
results/27_vit_seed{s}_naive_fold1.pt
results/68_swin_naive_fold{k}.pt
```

Approximate sizes: ResNet-50 about 95 MB, ConvNeXt-T and Swin-T about 110 MB, ViT-B/16 about 345 MB. Training scripts skip an existing checkpoint, so a run can be interrupted and resumed.

## Label mapping

`common.CLASSES` fixes the nine-class order used everywhere:

```
ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM
```

Do not reorder class folders; the numeric labels and every saved prediction depend on this order.
