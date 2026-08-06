# 🧬 DermStruct

## A Structure-Level Audit Framework for AI-Derived Disease Relationships in Skin Disease Diagnosis

<p align="center">
  <strong>From image-level classification to disease-level structural auditing</strong>
</p>

---

### 📌 Background

Deep learning models for dermatology are usually evaluated by **classification accuracy**, **F1-score**, or **confusion matrices**. However, these metrics do not fully explain whether a model has learned a meaningful structure among diseases.

**DermStruct** is designed to audit AI-derived skin disease representations at the **disease-relationship level**. Instead of asking only whether a model predicts the correct label, DermStruct asks:

- Do visually or clinically related diseases become close in the learned embedding space?
- Are disease relationships stable across CNN architectures?
- Do learned structures transfer to external datasets?
- Can representation similarity explain systematic diagnostic confusion?

This repository provides the code used to implement the DermStruct analysis workflow.

> ⚠️ This is a **code-only repository**. Raw images, trained checkpoints, embeddings, prediction files, result tables, and generated figures are intentionally not included.

---

### 🖼️ Paper Figure Preview

<p align="center">
  <img src="assets/overall_framework_preview.png" alt="DermStruct overall framework" width="780"/>
</p>

<p align="center">
  <em>DermStruct workflow: from multi-domain dermatology images to disease-structure discovery, validation, and diagnostic-error auditing.</em>
</p>

#### Representative Results

<p align="center">
  <img src="assets/table1_classification_performance.png" alt="Classification performance table" width="620"/>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/primary_disease_hierarchy_compact.png" alt="Primary AI-derived disease hierarchy" width="330"/><br/>
      <sub><b>Primary disease hierarchy</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/cross_model_stability_compact.png" alt="Cross-model stability" width="330"/><br/>
      <sub><b>Cross-model stability</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/cross_domain_transportability_compact.png" alt="Cross-domain transportability" width="330"/><br/>
      <sub><b>Cross-domain transportability</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/pair_level_profiles_compact.png" alt="Pair-level transportability profiles" width="330"/><br/>
      <sub><b>Pair-level transportability profiles</b></sub>
    </td>
  </tr>
</table>

---

### ✨ Project Highlights

- 🧠 **Multi-model dermatology classification**
  - MobileNetV3
  - DenseNet121
  - EfficientNetB0
  - ResNet50
  - RegNetY-400MF

- 🧩 **Disease-level representation analysis**
  - Penultimate-layer embedding extraction
  - Disease centroid construction
  - Cosine and inverse Euclidean similarity matrices

- 🌳 **AI-derived disease structure discovery**
  - Hierarchical clustering
  - K-means clustering
  - Clinical-reference correspondence analysis

- 🔁 **Cross-model stability**
  - Pairwise model correlation
  - Stable disease-pair filtering
  - Category-level agreement analysis

- 🌍 **Cross-domain transportability**
  - Shared-label external validation
  - Pair-level rank-shift analysis
  - Bootstrap and permutation reliability checks

- ⚠️ **Diagnostic error association**
  - Disease-pair confusion analysis
  - Similarity-confusion association
  - Evidence-based disease-pair refinement

---

### 🧪 Dataset Scope

The primary workflow is built around a **15-class skin disease dataset**:

| Abbreviation | Disease |
|---|---|
| ACNE | Acne |
| AK | Actinic Keratosis |
| BCC | Basal Cell Carcinoma |
| CP | Chickenpox |
| DF | Dermatofibroma |
| DE | Dyshidrotic Eczema |
| MEL | Melanoma |
| NF | Nail Fungus |
| NV | Nevus |
| NS | Normal Skin |
| PBK | Pigmented Benign Keratosis |
| RW | Ringworm |
| SK | Seborrheic Keratosis |
| SCC | Squamous Cell Carcinoma |
| VL | Vascular Lesion |

External datasets can be processed through explicit shared-label mapping. Dataset files are not redistributed in this repository.

---

### 🧭 Workflow Overview

```mermaid
flowchart LR
    A[Dataset audit] --> B[Model training]
    B --> C[Embedding extraction]
    C --> D[Disease centroids]
    D --> E[Similarity matrices]
    E --> F[Disease structure discovery]
    F --> G[Cross-model stability]
    F --> H[Cross-domain transportability]
    F --> I[Diagnostic error association]
    G --> J[Evidence-based refinement]
    H --> J
    I --> J
```

---

### 📂 Repository Structure

```text
DermStruct/
├── scripts/
│   ├── step0_dataset_audit.py
│   ├── step1_train_classification_models.py
│   ├── step3_extract_embeddings_and_centroids.py
│   ├── step4_compute_similarity_matrices.py
│   ├── step5_primary_disease_structure_discovery.py
│   ├── step6_cross_model_structure_filtering.py
│   ├── step7_cross_dataset_structure_filtering.py
│   ├── step8_diagnostic_error_association.py
│   └── step9_evidence_based_output_refinement.py
├── figure_scripts/
│   └── manuscript figure generation scripts
├── USAGE.md
├── requirements.txt
└── README.md
```

---

### 🧾 Pipeline Scripts

| Step | Script | Function |
|---:|---|---|
| 0 | `step0_dataset_audit.py` | Dataset audit, class counts, label mapping, clinical groups, train/validation/test split |
| 1 | `step1_train_classification_models.py` | CNN training, validation, test evaluation, checkpoints, confusion matrices |
| 3 | `step3_extract_embeddings_and_centroids.py` | Image-level embeddings and disease centroids |
| 4 | `step4_compute_similarity_matrices.py` | Disease-level similarity matrices and pairwise tables |
| 5 | `step5_primary_disease_structure_discovery.py` | Disease hierarchy, clustering, correspondence metrics, candidate edges |
| 6 | `step6_cross_model_structure_filtering.py` | Cross-model consistency and stable pair filtering |
| 7 | `step7_cross_dataset_structure_filtering.py` | External dataset processing and shared-label validation |
| 8 | `step8_diagnostic_error_association.py` | Similarity-confusion association and diagnostic error analysis |
| 9 | `step9_evidence_based_output_refinement.py` | Final evidence scoring, metric weighting, and refined disease-pair outputs |

---

### 🚀 Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run primary dataset audit:

```bash
python scripts/step0_dataset_audit.py \
  --dataset_dir /path/to/primary_skin_disease_dataset
```

Train the model panel:

```bash
python scripts/step1_train_classification_models.py \
  --models mobilenet_v3 densenet121 efficientnet_b0 resnet50 regnet_y_400mf
```

Extract embeddings:

```bash
python scripts/step3_extract_embeddings_and_centroids.py \
  --models mobilenet_v3 densenet121 efficientnet_b0 resnet50 regnet_y_400mf \
  --split test
```

Compute disease similarity:

```bash
python scripts/step4_compute_similarity_matrices.py \
  --models mobilenet_v3 densenet121 efficientnet_b0 resnet50 regnet_y_400mf
```

Discover the primary disease structure:

```bash
python scripts/step5_primary_disease_structure_discovery.py \
  --model mobilenet_v3
```

See [`USAGE.md`](USAGE.md) for more command templates.

---

### 📊 Main Analysis Modules

DermStruct supports the following manuscript-level analyses:

| Module | Main question |
|---|---|
| Classification performance | Do the CNNs learn accurate disease classifiers on the primary dataset? |
| Disease hierarchy | What disease-level structure emerges from AI representations? |
| Clinical correspondence | Does the AI-derived structure align with clinical reference groups? |
| Cross-model stability | Are disease relationships stable across model architectures? |
| Cross-domain transportability | Do disease relationships persist in external datasets? |
| Diagnostic error association | Does representation similarity explain systematic confusion? |
| Evidence refinement | Which disease pairs are most consistently supported? |

---

### 📈 Manuscript-Level Outputs

| Output | Description |
|---|---|
| Disease hierarchy | Dendrogram of AI-derived disease relationships from primary model representations |
| Cross-model stability | Agreement of disease-pair similarity structure across CNN architectures |
| Cross-domain transportability | Agreement between the primary dataset structure and external shared-label datasets |
| Pair-level profiles | Classification of disease pairs as transportable, dataset-sensitive, metric-discordant, or intermediate |
| Diagnostic error association | Relationship between disease-pair similarity and nonzero diagnostic confusion |
| Metric robustness | Comparison of main representation similarity measures |

---

### 🔒 Data Availability and Privacy

This repository does **not** contain:

- Raw dermatology images
- External dataset metadata
- Trained `.pth` checkpoints
- Image embeddings or disease centroids
- Prediction files
- Result CSV tables
- Generated manuscript figures

Users should obtain datasets from their original sources and configure local paths before running the scripts.

---

### 🧰 Environment

Core dependencies:

- Python
- PyTorch
- torchvision
- NumPy
- pandas
- SciPy
- scikit-learn
- Pillow
- matplotlib

Install with:

```bash
pip install -r requirements.txt
```

---

### 📎 Citation

If you use this code, please cite the associated manuscript:

```text
DermStruct: A Structure-Level Audit Framework for AI-Derived Disease Relationships in Skin Disease Diagnosis.
```

---

### 📬 Contact

For questions about the code or manuscript workflow, please open an issue on this repository.

---

### 📝 License

Please add a license file before public reuse or redistribution. If no license is provided, all rights are reserved by default.
