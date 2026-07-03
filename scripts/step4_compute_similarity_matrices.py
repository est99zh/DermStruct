from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
DEFAULT_EMBEDDING_DIR = PROJECT_DIR / "results" / "embeddings"
DEFAULT_CONFUSION_DIR = PROJECT_DIR / "results" / "classification" / "confusion_matrices"
DEFAULT_GROUP_CSV = PROJECT_DIR / "results" / "data_audit" / "clinical_group_mapping.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "results" / "similarity"

DISEASE_LABELS = [
    "Acne",
    "Actinic Keratosis",
    "Basal Cell Carcinoma",
    "Chickenpox",
    "Dermatofibroma",
    "Dyshidrotic Eczema",
    "Melanoma",
    "Nail Fungus",
    "Nevus",
    "Normal Skin",
    "Pigmented Benign Keratosis",
    "Ringworm",
    "Seborrheic Keratosis",
    "Squamous Cell Carcinoma",
    "Vascular Lesion",
]

CLINICAL_GROUP_FALLBACK = {
    "Acne": "Inflammatory",
    "Dyshidrotic Eczema": "Inflammatory",
    "Chickenpox": "Infectious",
    "Ringworm": "Infectious",
    "Nail Fungus": "Infectious",
    "Nevus": "Benign lesion",
    "Pigmented Benign Keratosis": "Benign lesion",
    "Seborrheic Keratosis": "Benign lesion",
    "Dermatofibroma": "Benign lesion",
    "Actinic Keratosis": "Precancerous",
    "Vascular Lesion": "Benign lesion",
    "Basal Cell Carcinoma": "Malignant",
    "Melanoma": "Malignant",
    "Squamous Cell Carcinoma": "Malignant",
    "Normal Skin": "Normal",
}

MODEL_ALIASES = {
    "mobilenet_v3": "mobilenet_v3",
    "MobileNetV3": "mobilenet_v3",
    "mobilenetv3": "mobilenet_v3",
    "densenet121": "densenet121",
    "DenseNet121": "densenet121",
    "efficientnet_b0": "efficientnet_b0",
    "EfficientNetB0": "efficientnet_b0",
    "efficientnetb0": "efficientnet_b0",
    "resnet50": "resnet50",
    "ResNet50": "resnet50",
    "mobilenet_v2": "mobilenet_v2",
    "MobileNetV2": "mobilenet_v2",
    "mobilenetv2": "mobilenet_v2",
}

MODEL_ORDER = [
    "mobilenet_v3",
    "densenet121",
    "efficientnet_b0",
    "resnet50",
    "mobilenet_v2",
]


def normalize_model_names(raw_names: list[str] | None) -> list[str]:
    if not raw_names:
        return MODEL_ORDER.copy()
    normalized = []
    for name in raw_names:
        if name not in MODEL_ALIASES:
            valid = ", ".join(MODEL_ORDER)
            raise ValueError(f"Unsupported model '{name}'. Valid models: {valid}")
        model_name = MODEL_ALIASES[name]
        if model_name not in normalized:
            normalized.append(model_name)
    return normalized


def load_clinical_groups(group_csv: Path) -> dict[str, str]:
    if not group_csv.exists():
        return CLINICAL_GROUP_FALLBACK.copy()
    group_df = pd.read_csv(group_csv)
    if {"disease_label", "clinical_group"}.issubset(group_df.columns):
        group_df = group_df.copy()
        group_df["disease_label"] = group_df["disease_label"].replace({"Dermato Fibroma": "Dermatofibroma"})
        return dict(zip(group_df["disease_label"], group_df["clinical_group"]))
    return CLINICAL_GROUP_FALLBACK.copy()


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("feature_")]
    return sorted(cols, key=lambda c: int(c.split("_", 1)[1]))


def load_centroids(model_name: str, embedding_dir: Path) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    centroid_path = embedding_dir / model_name / f"{model_name}_disease_centroids.csv"
    if not centroid_path.exists():
        raise FileNotFoundError(f"Centroid file not found: {centroid_path}")

    df = pd.read_csv(centroid_path)
    required = {"class_name", "class_index"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{centroid_path} is missing required columns: {missing}")

    df = df.copy()
    df["class_name"] = df["class_name"].replace({"Dermato Fibroma": "Dermatofibroma"})
    unknown = sorted(set(df["class_name"]) - set(DISEASE_LABELS))
    if unknown:
        raise ValueError(f"Unknown disease labels in centroid file: {unknown}")

    if df["class_name"].nunique() != len(DISEASE_LABELS):
        raise ValueError(
            f"Expected 15 disease centroids, found {df['class_name'].nunique()} in {centroid_path}"
        )

    features = feature_columns(df)
    if not features:
        raise ValueError(f"No feature_* columns found in {centroid_path}")

    ordered = (
        df.set_index("class_name")
        .loc[DISEASE_LABELS]
        .reset_index()
    )
    if "clinical_group" not in ordered.columns:
        ordered["clinical_group"] = ordered["class_name"].map(CLINICAL_GROUP_FALLBACK)
    matrix = ordered[features].to_numpy(dtype=np.float64)
    return ordered, matrix, features


def load_confusion_matrix(model_name: str, confusion_dir: Path) -> np.ndarray:
    confusion_path = confusion_dir / f"{model_name}_normalized_confusion_matrix.csv"
    if not confusion_path.exists():
        raise FileNotFoundError(f"Normalized confusion matrix not found: {confusion_path}")

    raw = pd.read_csv(confusion_path, index_col=0)
    raw.index = raw.index.map(str).str.strip().to_series().replace({"Dermato Fibroma": "Dermatofibroma"})
    raw.columns = raw.columns.map(str).str.strip()
    raw.columns = pd.Index(raw.columns).to_series().replace({"Dermato Fibroma": "Dermatofibroma"}).values

    if raw.shape != (len(DISEASE_LABELS), len(DISEASE_LABELS)):
        raise ValueError(f"Confusion matrix must be 15 x 15, found {raw.shape} in {confusion_path}")

    index_set = set(raw.index)
    column_set = set(raw.columns)
    disease_set = set(DISEASE_LABELS)

    if index_set == disease_set and column_set == disease_set:
        ordered = raw.loc[DISEASE_LABELS, DISEASE_LABELS]
    else:
        index_as_int = pd.to_numeric(raw.index, errors="coerce")
        columns_as_int = pd.to_numeric(raw.columns, errors="coerce")
        expected_indices = set(range(len(DISEASE_LABELS)))
        if set(index_as_int.dropna().astype(int)) == expected_indices and set(columns_as_int.dropna().astype(int)) == expected_indices:
            raw.index = index_as_int.astype(int)
            raw.columns = columns_as_int.astype(int)
            ordered = raw.loc[list(range(len(DISEASE_LABELS))), list(range(len(DISEASE_LABELS)))]
            ordered.index = DISEASE_LABELS
            ordered.columns = DISEASE_LABELS
        else:
            raise ValueError(
                "Confusion matrix row/column labels are neither disease names nor class indices "
                f"in {confusion_path}"
            )

    return ordered.to_numpy(dtype=np.float64)


def euclidean_minmax_similarity(distance_matrix: np.ndarray) -> np.ndarray:
    n = distance_matrix.shape[0]
    offdiag_mask = ~np.eye(n, dtype=bool)
    offdiag = distance_matrix[offdiag_mask]
    d_min = float(offdiag.min())
    d_max = float(offdiag.max())
    if np.isclose(d_max, d_min):
        sim = np.ones_like(distance_matrix, dtype=np.float64)
    else:
        sim = 1.0 - ((distance_matrix - d_min) / (d_max - d_min))
    np.fill_diagonal(sim, 1.0)
    return sim


def confusion_similarity(normalized_confusion: np.ndarray) -> np.ndarray:
    sim = (normalized_confusion + normalized_confusion.T) / 2.0
    np.fill_diagonal(sim, 1.0)
    return sim


def save_matrix(matrix: np.ndarray, path: Path) -> None:
    pd.DataFrame(matrix, index=DISEASE_LABELS, columns=DISEASE_LABELS).to_csv(path)


def build_pairwise_table(
    model_name: str,
    centroid_df: pd.DataFrame,
    clinical_groups: dict[str, str],
    cosine_matrix: np.ndarray,
    euclidean_distance_matrix: np.ndarray,
    euclidean_inverse_matrix: np.ndarray,
    euclidean_minmax_matrix: np.ndarray,
    confusion_matrix: np.ndarray,
) -> pd.DataFrame:
    class_index_map = dict(zip(centroid_df["class_name"], centroid_df["class_index"]))
    rows = []
    n = len(DISEASE_LABELS)
    for i in range(n):
        for j in range(i + 1, n):
            disease_i = DISEASE_LABELS[i]
            disease_j = DISEASE_LABELS[j]
            group_i = clinical_groups.get(disease_i, centroid_df.loc[centroid_df["class_name"] == disease_i, "clinical_group"].iloc[0])
            group_j = clinical_groups.get(disease_j, centroid_df.loc[centroid_df["class_name"] == disease_j, "clinical_group"].iloc[0])
            rows.append(
                {
                    "model": model_name,
                    "disease_i": disease_i,
                    "disease_j": disease_j,
                    "class_index_i": int(class_index_map[disease_i]),
                    "class_index_j": int(class_index_map[disease_j]),
                    "clinical_group_i": group_i,
                    "clinical_group_j": group_j,
                    "same_clinical_group": bool(group_i == group_j),
                    "cosine_similarity": float(cosine_matrix[i, j]),
                    "euclidean_distance": float(euclidean_distance_matrix[i, j]),
                    "euclidean_inverse_similarity": float(euclidean_inverse_matrix[i, j]),
                    "euclidean_minmax_similarity": float(euclidean_minmax_matrix[i, j]),
                    "confusion_similarity": float(confusion_matrix[i, j]),
                }
            )
    return pd.DataFrame(rows)


def offdiag_values(matrix: np.ndarray) -> np.ndarray:
    return matrix[~np.eye(matrix.shape[0], dtype=bool)]


def process_model(
    model_name: str,
    embedding_dir: Path,
    confusion_dir: Path,
    output_dir: Path,
    clinical_groups: dict[str, str],
) -> tuple[pd.DataFrame | None, dict]:
    model_output_dir = output_dir / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    centroid_df, centroid_matrix, features = load_centroids(model_name, embedding_dir)
    if centroid_matrix.shape[0] != len(DISEASE_LABELS):
        raise ValueError(f"{model_name}: centroid matrix has {centroid_matrix.shape[0]} rows, expected 15.")

    normalized_confusion = load_confusion_matrix(model_name, confusion_dir)
    if normalized_confusion.shape != (len(DISEASE_LABELS), len(DISEASE_LABELS)):
        raise ValueError(
            f"{model_name}: normalized confusion matrix shape is {normalized_confusion.shape}, expected 15 x 15."
        )

    cosine_matrix = cosine_similarity(centroid_matrix)
    euclidean_distance_matrix = cdist(centroid_matrix, centroid_matrix, metric="euclidean")
    euclidean_inverse_matrix = 1.0 / (1.0 + euclidean_distance_matrix)
    np.fill_diagonal(euclidean_inverse_matrix, 1.0)
    euclidean_minmax_matrix = euclidean_minmax_similarity(euclidean_distance_matrix)
    confusion_matrix = confusion_similarity(normalized_confusion)

    save_matrix(cosine_matrix, model_output_dir / f"{model_name}_cosine_similarity_matrix.csv")
    save_matrix(euclidean_distance_matrix, model_output_dir / f"{model_name}_euclidean_distance_matrix.csv")
    save_matrix(euclidean_inverse_matrix, model_output_dir / f"{model_name}_euclidean_inverse_similarity_matrix.csv")
    save_matrix(euclidean_minmax_matrix, model_output_dir / f"{model_name}_euclidean_minmax_similarity_matrix.csv")
    save_matrix(confusion_matrix, model_output_dir / f"{model_name}_confusion_similarity_matrix.csv")

    pairwise_df = build_pairwise_table(
        model_name=model_name,
        centroid_df=centroid_df,
        clinical_groups=clinical_groups,
        cosine_matrix=cosine_matrix,
        euclidean_distance_matrix=euclidean_distance_matrix,
        euclidean_inverse_matrix=euclidean_inverse_matrix,
        euclidean_minmax_matrix=euclidean_minmax_matrix,
        confusion_matrix=confusion_matrix,
    )
    if len(pairwise_df) != 105:
        raise ValueError(f"{model_name}: expected 105 pairwise rows, found {len(pairwise_df)}")
    pairwise_df.to_csv(model_output_dir / f"{model_name}_pairwise_similarity_table.csv", index=False)

    summary = {
        "model": model_name,
        "n_classes": int(len(DISEASE_LABELS)),
        "n_pairs": int(len(pairwise_df)),
        "embedding_dim": int(len(features)),
        "cosine_min": float(cosine_matrix.min()),
        "cosine_max": float(cosine_matrix.max()),
        "cosine_mean_offdiag": float(offdiag_values(cosine_matrix).mean()),
        "euclidean_distance_min_offdiag": float(offdiag_values(euclidean_distance_matrix).min()),
        "euclidean_distance_max_offdiag": float(offdiag_values(euclidean_distance_matrix).max()),
        "euclidean_distance_mean_offdiag": float(offdiag_values(euclidean_distance_matrix).mean()),
        "euclidean_inverse_similarity_mean_offdiag": float(offdiag_values(euclidean_inverse_matrix).mean()),
        "euclidean_minmax_similarity_mean_offdiag": float(offdiag_values(euclidean_minmax_matrix).mean()),
        "confusion_similarity_mean_offdiag": float(offdiag_values(confusion_matrix).mean()),
        "computation_success": True,
        "error_message": "",
    }
    return pairwise_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute disease-level similarity matrices from disease centroids and normalized confusion matrices."
    )
    parser.add_argument("--models", nargs="*", default=None, help="Models to process.")
    parser.add_argument("--embedding_dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--confusion_dir", type=Path, default=DEFAULT_CONFUSION_DIR)
    parser.add_argument("--clinical_group_csv", type=Path, default=DEFAULT_GROUP_CSV)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_names = normalize_model_names(args.models)
    clinical_groups = load_clinical_groups(args.clinical_group_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "models": model_names,
        "embedding_dir": str(args.embedding_dir),
        "confusion_dir": str(args.confusion_dir),
        "clinical_group_csv": str(args.clinical_group_csv),
        "output_dir": str(args.output_dir),
        "note": "This script only writes CSV/JSON data files. It does not generate figures or perform clustering/UMAP/t-SNE/network analysis.",
    }
    with (args.output_dir / "similarity_computation_config.json").open("w") as f:
        json.dump(config, f, indent=2)

    all_pairwise = []
    summary_rows = []
    for model_name in model_names:
        print(f"Computing similarity matrices: {model_name}", flush=True)
        try:
            pairwise_df, summary = process_model(
                model_name=model_name,
                embedding_dir=args.embedding_dir,
                confusion_dir=args.confusion_dir,
                output_dir=args.output_dir,
                clinical_groups=clinical_groups,
            )
            if pairwise_df is not None:
                all_pairwise.append(pairwise_df)
            print(f"{model_name}: success | pairs={summary['n_pairs']}", flush=True)
        except Exception as exc:
            summary = {
                "model": model_name,
                "n_classes": "",
                "n_pairs": "",
                "embedding_dim": "",
                "cosine_min": "",
                "cosine_max": "",
                "cosine_mean_offdiag": "",
                "euclidean_distance_min_offdiag": "",
                "euclidean_distance_max_offdiag": "",
                "euclidean_distance_mean_offdiag": "",
                "euclidean_inverse_similarity_mean_offdiag": "",
                "euclidean_minmax_similarity_mean_offdiag": "",
                "confusion_similarity_mean_offdiag": "",
                "computation_success": False,
                "error_message": f"{type(exc).__name__}: {exc}",
            }
            print(f"{model_name}: failed | {summary['error_message']}", flush=True)
        summary_rows.append(summary)

    if all_pairwise:
        pd.concat(all_pairwise, ignore_index=True).to_csv(
            args.output_dir / "all_models_pairwise_similarity_table.csv",
            index=False,
        )
    else:
        pd.DataFrame().to_csv(args.output_dir / "all_models_pairwise_similarity_table.csv", index=False)

    pd.DataFrame(summary_rows).to_csv(args.output_dir / "similarity_computation_summary.csv", index=False)
    print(f"Saved summary: {args.output_dir / 'similarity_computation_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
