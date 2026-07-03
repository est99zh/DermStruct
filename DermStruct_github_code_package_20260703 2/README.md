# DermStruct Code Package

This repository contains code for the DermStruct skin disease structure analysis workflow.
It is a **code-only** package prepared for GitHub upload. Raw datasets, trained checkpoints,
embeddings, result tables, and generated figures are intentionally excluded.

## Pipeline Overview

Main analysis scripts are in `scripts/`:

1. `step0_dataset_audit.py` - dataset audit, label mapping, and train/validation/test split.
2. `step1_train_classification_models.py` - classification model training and evaluation.
3. `step3_extract_embeddings_and_centroids.py` - test-set embedding extraction and disease centroid calculation.
4. `step4_compute_similarity_matrices.py` - disease-level similarity matrix construction.
5. `step5_primary_disease_structure_discovery.py` - primary model structure discovery, clustering, and correspondence metrics.
6. `step6_cross_model_structure_filtering.py` - cross-model structure stability analysis.
7. `step7_cross_dataset_structure_filtering.py` - external dataset processing and cross-dataset filtering.
8. `step8_diagnostic_error_association.py` - diagnostic error association analysis.
9. `step9_evidence_based_output_refinement.py` - evidence-based final pair and metric refinement.

Figure-generation scripts that were available in the working project are in `figure_scripts/`.
These scripts expect the relevant result CSV/NPY files to exist locally and do not include data.

## Data Availability

No image data, derived embeddings, checkpoints, predictions, or result tables are included in this package.
Users must provide their own dataset paths and regenerate outputs locally.

## Environment

Install core dependencies with:

```bash
pip install -r requirements.txt
```

The original workflow used Python, PyTorch, torchvision, pandas, NumPy, SciPy, scikit-learn,
Pillow, and matplotlib.

## Notes for Reproducibility

- The analysis scripts use fixed random seeds where specified in the workflow.
- Dataset paths are expected to be provided through command-line arguments or edited locally.
- Large files and generated outputs are excluded by `.gitignore` to avoid accidental upload.

