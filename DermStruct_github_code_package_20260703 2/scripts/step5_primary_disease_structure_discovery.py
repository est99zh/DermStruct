from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


SEED = 42
PRIMARY_MODEL = "mobilenet_v3"

PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
DEFAULT_EMBEDDING_DIR = PROJECT_DIR / "results" / "embeddings"
DEFAULT_SIMILARITY_DIR = PROJECT_DIR / "results" / "similarity"
DEFAULT_GROUP_CSV = PROJECT_DIR / "results" / "data_audit" / "clinical_group_mapping.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_DIR / "results" / "primary_structure"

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

SIMILARITY_METRICS = [
    "cosine_similarity",
    "euclidean_inverse_similarity",
    "euclidean_minmax_similarity",
    "confusion_similarity",
]

NETWORK_METRICS = [
    "cosine_similarity",
    "euclidean_minmax_similarity",
    "confusion_similarity",
]


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("feature_")]
    return sorted(cols, key=lambda c: int(c.split("_", 1)[1]))


def load_clinical_groups(group_csv: Path) -> dict[str, str]:
    if not group_csv.exists():
        return CLINICAL_GROUP_FALLBACK.copy()
    group_df = pd.read_csv(group_csv)
    if {"disease_label", "clinical_group"}.issubset(group_df.columns):
        group_df = group_df.copy()
        group_df["disease_label"] = group_df["disease_label"].replace({"Dermato Fibroma": "Dermatofibroma"})
        return dict(zip(group_df["disease_label"], group_df["clinical_group"]))
    return CLINICAL_GROUP_FALLBACK.copy()


def load_centroids(model: str, embedding_dir: Path, clinical_groups: dict[str, str]) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    centroid_path = embedding_dir / model / f"{model}_disease_centroids.csv"
    if not centroid_path.exists():
        raise FileNotFoundError(f"Disease centroid file not found: {centroid_path}")

    df = pd.read_csv(centroid_path)
    required = {"class_name", "class_index"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{centroid_path} is missing required columns: {missing}")

    df = df.copy()
    df["class_name"] = df["class_name"].replace({"Dermato Fibroma": "Dermatofibroma"})
    if "clinical_group" not in df.columns:
        df["clinical_group"] = df["class_name"].map(clinical_groups)
    else:
        df["clinical_group"] = df["clinical_group"].fillna(df["class_name"].map(clinical_groups))

    features = feature_columns(df)
    if not features:
        raise ValueError(f"No feature_* columns found in {centroid_path}")

    unknown = sorted(set(df["class_name"]) - set(DISEASE_LABELS))
    if unknown:
        raise ValueError(f"Unknown disease labels in centroid file: {unknown}")
    if df["class_name"].nunique() != len(DISEASE_LABELS):
        raise ValueError(f"Expected 15 disease centroids, found {df['class_name'].nunique()}")
    if df["clinical_group"].isna().any():
        missing_groups = sorted(df.loc[df["clinical_group"].isna(), "class_name"].unique())
        raise ValueError(f"Missing clinical_group for: {missing_groups}")

    ordered = df.sort_values("class_index").reset_index(drop=True)
    expected_indices = list(range(len(DISEASE_LABELS)))
    if ordered["class_index"].astype(int).tolist() != expected_indices:
        raise ValueError("class_index must be exactly 0 to 14 after sorting.")
    expected_by_index = [DISEASE_LABELS[i] for i in expected_indices]
    if ordered["class_name"].tolist() != expected_by_index:
        raise ValueError("Disease class order does not match the expected class_index order.")

    centroid_matrix = ordered[features].to_numpy(dtype=np.float64)
    return ordered, centroid_matrix, features


def write_input_check(
    output_dir: Path,
    centroid_df: pd.DataFrame,
    features: list[str],
    pairwise_path: Path,
    image_embedding_path: Path,
    image_metadata_path: Path,
) -> None:
    rows = []
    for _, row in centroid_df.iterrows():
        rows.append(
            {
                "model": PRIMARY_MODEL,
                "class_name": row["class_name"],
                "class_index": int(row["class_index"]),
                "clinical_group": row["clinical_group"],
                "has_centroid": True,
                "embedding_dim": len(features),
                "pairwise_table_exists": pairwise_path.exists(),
                "image_embedding_file_exists": image_embedding_path.exists(),
                "image_metadata_file_exists": image_metadata_path.exists(),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "primary_structure_input_check.csv", index=False)


def run_hierarchical(
    model: str,
    centroid_df: pd.DataFrame,
    centroid_matrix: np.ndarray,
    output_dir: Path,
) -> tuple[np.ndarray, pd.DataFrame]:
    z = linkage(centroid_matrix, method="ward", metric="euclidean")
    linkage_rows = []
    for step, row in enumerate(z, start=1):
        linkage_rows.append(
            {
                "merge_step": step,
                "cluster_1": int(row[0]),
                "cluster_2": int(row[1]),
                "distance": float(row[2]),
                "sample_count": int(row[3]),
            }
        )
    pd.DataFrame(linkage_rows).to_csv(output_dir / "hierarchical_linkage_matrix.csv", index=False)

    leaf_order = leaves_list(z)
    leaf_rows = []
    for order, idx in enumerate(leaf_order, start=1):
        row = centroid_df.iloc[int(idx)]
        leaf_rows.append(
            {
                "leaf_order": order,
                "class_name": row["class_name"],
                "class_index": int(row["class_index"]),
                "clinical_group": row["clinical_group"],
            }
        )
    pd.DataFrame(leaf_rows).to_csv(output_dir / "hierarchical_leaf_order.csv", index=False)

    cluster_rows = []
    for k in range(2, 11):
        labels = fcluster(z, t=k, criterion="maxclust")
        for idx, cluster_label in enumerate(labels):
            row = centroid_df.iloc[idx]
            cluster_rows.append(
                {
                    "model": model,
                    "method": "hierarchical_ward",
                    "k": k,
                    "class_name": row["class_name"],
                    "class_index": int(row["class_index"]),
                    "clinical_group": row["clinical_group"],
                    "cluster_label": int(cluster_label),
                }
            )
    labels_df = pd.DataFrame(cluster_rows)
    labels_df.to_csv(output_dir / "hierarchical_cluster_labels_k2_to_k10.csv", index=False)
    return z, labels_df


def run_kmeans(
    model: str,
    centroid_df: pd.DataFrame,
    centroid_matrix: np.ndarray,
    output_dir: Path,
) -> pd.DataFrame:
    label_rows = []
    summary_rows = []
    for k in range(2, 11):
        kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=50)
        labels = kmeans.fit_predict(centroid_matrix)
        sil = silhouette_score(centroid_matrix, labels, metric="euclidean")
        for idx, cluster_label in enumerate(labels):
            row = centroid_df.iloc[idx]
            label_rows.append(
                {
                    "model": model,
                    "method": "kmeans",
                    "k": k,
                    "class_name": row["class_name"],
                    "class_index": int(row["class_index"]),
                    "clinical_group": row["clinical_group"],
                    "cluster_label": int(cluster_label) + 1,
                }
            )
        summary_rows.append(
            {
                "model": model,
                "method": "kmeans",
                "k": k,
                "inertia": float(kmeans.inertia_),
                "silhouette_score": float(sil),
                "n_clusters": int(k),
                "random_seed": SEED,
            }
        )

    labels_df = pd.DataFrame(label_rows)
    labels_df.to_csv(output_dir / "kmeans_cluster_labels_k2_to_k10.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(output_dir / "kmeans_clustering_summary.csv", index=False)
    return labels_df


def cluster_purity(true_groups: np.ndarray, cluster_labels: np.ndarray) -> float:
    total = len(true_groups)
    correct = 0
    for cluster_id in np.unique(cluster_labels):
        members = true_groups[cluster_labels == cluster_id]
        values, counts = np.unique(members, return_counts=True)
        del values
        correct += int(counts.max())
    return correct / total if total else np.nan


def compute_clinical_consistency(
    model: str,
    hierarchical_labels: pd.DataFrame,
    kmeans_labels: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    combined = pd.concat([hierarchical_labels, kmeans_labels], ignore_index=True)
    rows = []
    for (method, k), part in combined.groupby(["method", "k"], sort=True):
        ordered = part.sort_values("class_index").reset_index(drop=True)
        true_groups = ordered["clinical_group"].to_numpy()
        labels = ordered["cluster_label"].to_numpy()
        rows.append(
            {
                "model": model,
                "clustering_method": method,
                "k": int(k),
                "ari": float(adjusted_rand_score(true_groups, labels)),
                "nmi": float(normalized_mutual_info_score(true_groups, labels)),
                "purity": float(cluster_purity(true_groups, labels)),
                "n_classes": int(len(ordered)),
                "n_clinical_groups": int(ordered["clinical_group"].nunique()),
            }
        )
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_dir / "clinical_consistency_metrics.csv", index=False)
    return metrics_df


def load_pairwise_table(model: str, similarity_dir: Path) -> pd.DataFrame:
    pairwise_path = similarity_dir / model / f"{model}_pairwise_similarity_table.csv"
    if not pairwise_path.exists():
        raise FileNotFoundError(f"Pairwise similarity table not found: {pairwise_path}")
    pairwise_df = pd.read_csv(pairwise_path)
    required = {
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "cosine_similarity",
        "euclidean_distance",
        "euclidean_inverse_similarity",
        "euclidean_minmax_similarity",
        "confusion_similarity",
    }
    missing = sorted(required - set(pairwise_df.columns))
    if missing:
        raise ValueError(f"{pairwise_path} is missing required columns: {missing}")
    if len(pairwise_df) != 105:
        raise ValueError(f"Expected 105 disease pairs, found {len(pairwise_df)}")
    pairwise_df = pairwise_df.copy()
    pairwise_df["same_clinical_group"] = pairwise_df["same_clinical_group"].astype(str).str.lower().isin(["true", "1", "yes"])
    return pairwise_df


def summarize_within_between(model: str, pairwise_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []
    for metric in SIMILARITY_METRICS:
        for group_type, mask in [
            ("within_clinical_group", pairwise_df["same_clinical_group"]),
            ("between_clinical_group", ~pairwise_df["same_clinical_group"]),
        ]:
            values = pairwise_df.loc[mask, metric].astype(float)
            rows.append(
                {
                    "model": model,
                    "similarity_metric": metric,
                    "group_type": group_type,
                    "n_pairs": int(values.shape[0]),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_dir / "within_between_similarity_summary.csv", index=False)
    return summary_df


def top_disease_pairs(model: str, pairwise_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []
    base_cols = [
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "cosine_similarity",
        "euclidean_distance",
        "euclidean_inverse_similarity",
        "euclidean_minmax_similarity",
        "confusion_similarity",
    ]
    for metric in SIMILARITY_METRICS:
        ranked = pairwise_df.sort_values(metric, ascending=False).head(20).reset_index(drop=True)
        for rank, row in ranked.iterrows():
            record = {
                "model": model,
                "metric": metric,
                "rank": rank + 1,
                "similarity_value": float(row[metric]),
            }
            record.update({col: row[col] for col in base_cols})
            rows.append(record)
    top_df = pd.DataFrame(rows)
    top_df.to_csv(output_dir / "top_disease_pairs_by_metric.csv", index=False)
    return top_df


def canonical_edge(disease_a: str, disease_b: str) -> tuple[str, str]:
    order = {label: idx for idx, label in enumerate(DISEASE_LABELS)}
    return tuple(sorted([disease_a, disease_b], key=lambda d: order[d]))


def candidate_network_edges(model: str, pairwise_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []
    base_cols = [
        "cosine_similarity",
        "euclidean_distance",
        "euclidean_inverse_similarity",
        "euclidean_minmax_similarity",
        "confusion_similarity",
    ]

    for metric in NETWORK_METRICS:
        seen = set()
        for disease in DISEASE_LABELS:
            disease_pairs = pairwise_df[
                (pairwise_df["disease_i"] == disease) | (pairwise_df["disease_j"] == disease)
            ].sort_values(metric, ascending=False).head(3)
            for _, row in disease_pairs.iterrows():
                source, target = canonical_edge(row["disease_i"], row["disease_j"])
                key = (metric, "top3_per_disease", source, target)
                if key in seen:
                    continue
                seen.add(key)
                source_group = row["clinical_group_i"] if row["disease_i"] == source else row["clinical_group_j"]
                target_group = row["clinical_group_j"] if row["disease_j"] == target else row["clinical_group_i"]
                record = {
                    "model": model,
                    "metric": metric,
                    "edge_selection_method": "top3_per_disease",
                    "source_disease": source,
                    "target_disease": target,
                    "source_clinical_group": source_group,
                    "target_clinical_group": target_group,
                    "same_clinical_group": bool(source_group == target_group),
                    "similarity_value": float(row[metric]),
                }
                record.update({col: row[col] for col in base_cols})
                rows.append(record)

        global_top = pairwise_df.sort_values(metric, ascending=False).head(20)
        for _, row in global_top.iterrows():
            source, target = canonical_edge(row["disease_i"], row["disease_j"])
            source_group = row["clinical_group_i"] if row["disease_i"] == source else row["clinical_group_j"]
            target_group = row["clinical_group_j"] if row["disease_j"] == target else row["clinical_group_i"]
            record = {
                "model": model,
                "metric": metric,
                "edge_selection_method": "global_top20",
                "source_disease": source,
                "target_disease": target,
                "source_clinical_group": source_group,
                "target_clinical_group": target_group,
                "same_clinical_group": bool(source_group == target_group),
                "similarity_value": float(row[metric]),
            }
            record.update({col: row[col] for col in base_cols})
            rows.append(record)

    edges_df = pd.DataFrame(rows)
    edges_df.to_csv(output_dir / "candidate_network_edges.csv", index=False)
    return edges_df


def disease_2d_coordinates(
    model: str,
    centroid_df: pd.DataFrame,
    centroid_matrix: np.ndarray,
    output_dir: Path,
) -> tuple[pd.DataFrame, str]:
    rows = []

    pca_coords = PCA(n_components=2, random_state=SEED).fit_transform(centroid_matrix)
    for idx, (x, y) in enumerate(pca_coords):
        row = centroid_df.iloc[idx]
        rows.append(
            {
                "model": model,
                "method": "pca",
                "class_name": row["class_name"],
                "class_index": int(row["class_index"]),
                "clinical_group": row["clinical_group"],
                "x": float(x),
                "y": float(y),
            }
        )

    tsne_coords = TSNE(
        n_components=2,
        random_state=SEED,
        perplexity=5,
        init="pca",
        learning_rate="auto",
    ).fit_transform(centroid_matrix)
    for idx, (x, y) in enumerate(tsne_coords):
        row = centroid_df.iloc[idx]
        rows.append(
            {
                "model": model,
                "method": "tsne",
                "class_name": row["class_name"],
                "class_index": int(row["class_index"]),
                "clinical_group": row["clinical_group"],
                "x": float(x),
                "y": float(y),
            }
        )

    umap_message = ""
    try:
        import umap  # type: ignore

        umap_coords = umap.UMAP(
            n_components=2,
            random_state=SEED,
            n_neighbors=5,
            min_dist=0.1,
            metric="euclidean",
        ).fit_transform(centroid_matrix)
        for idx, (x, y) in enumerate(umap_coords):
            row = centroid_df.iloc[idx]
            rows.append(
                {
                    "model": model,
                    "method": "umap",
                    "class_name": row["class_name"],
                    "class_index": int(row["class_index"]),
                    "clinical_group": row["clinical_group"],
                    "x": float(x),
                    "y": float(y),
                }
            )
    except Exception as exc:
        umap_message = f"UMAP skipped: {type(exc).__name__}: {exc}"

    coords_df = pd.DataFrame(rows)
    coords_df.to_csv(output_dir / "disease_centroid_2d_coordinates.csv", index=False)
    return coords_df, umap_message


def image_level_pca_coordinates(model: str, embedding_dir: Path, output_dir: Path) -> pd.DataFrame:
    embedding_path = embedding_dir / model / f"{model}_test_embeddings.npy"
    metadata_path = embedding_dir / model / f"{model}_test_embedding_metadata.csv"
    if not embedding_path.exists():
        raise FileNotFoundError(f"Image-level embedding file not found: {embedding_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Image-level metadata file not found: {metadata_path}")

    embeddings = np.load(embedding_path)
    metadata_df = pd.read_csv(metadata_path)
    if len(metadata_df) != embeddings.shape[0]:
        raise ValueError(
            f"Image metadata rows ({len(metadata_df)}) do not match embeddings ({embeddings.shape[0]})."
        )

    coords = PCA(n_components=2, random_state=SEED).fit_transform(embeddings)
    rows = []
    for idx, (x, y) in enumerate(coords):
        row = metadata_df.iloc[idx]
        rows.append(
            {
                "model": model,
                "method": "pca",
                "image_path": row["image_path"],
                "file_name": row["file_name"],
                "class_name": row["class_name"],
                "class_index": int(row["class_index"]),
                "clinical_group": row["clinical_group"],
                "x": float(x),
                "y": float(y),
            }
        )
    coords_df = pd.DataFrame(rows)
    coords_df.to_csv(output_dir / "image_level_pca_coordinates.csv", index=False)
    return coords_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute primary MobileNetV3 disease structure discovery data tables."
    )
    parser.add_argument("--model", default=PRIMARY_MODEL, help="Primary model. Only mobilenet_v3 is supported.")
    parser.add_argument("--embedding_dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--similarity_dir", type=Path, default=DEFAULT_SIMILARITY_DIR)
    parser.add_argument("--clinical_group_csv", type=Path, default=DEFAULT_GROUP_CSV)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--compute_image_level_coordinates", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = args.model
    if model != PRIMARY_MODEL:
        raise ValueError("Step 5 is restricted to the primary model: mobilenet_v3")

    output_dir = args.output_root / model
    output_dir.mkdir(parents=True, exist_ok=True)
    pairwise_path = args.similarity_dir / model / f"{model}_pairwise_similarity_table.csv"
    image_embedding_path = args.embedding_dir / model / f"{model}_test_embeddings.npy"
    image_metadata_path = args.embedding_dir / model / f"{model}_test_embedding_metadata.csv"

    config = {
        "model": model,
        "seed": SEED,
        "embedding_dir": str(args.embedding_dir),
        "similarity_dir": str(args.similarity_dir),
        "clinical_group_csv": str(args.clinical_group_csv),
        "output_dir": str(output_dir),
        "compute_image_level_coordinates": bool(args.compute_image_level_coordinates),
        "note": "This script only writes data files. It does not generate figures or visualizations.",
    }
    with (output_dir / "primary_structure_discovery_config.json").open("w") as f:
        json.dump(config, f, indent=2)

    status = {
        "model": model,
        "n_classes": "",
        "embedding_dim": "",
        "n_pairwise_pairs": "",
        "hierarchical_success": False,
        "kmeans_success": False,
        "clinical_consistency_success": False,
        "within_between_similarity_success": False,
        "top_pairs_success": False,
        "candidate_network_edges_success": False,
        "disease_2d_coordinates_success": False,
        "image_level_coordinates_computed": False,
        "error_message": "",
    }
    error_messages = []

    clinical_groups = load_clinical_groups(args.clinical_group_csv)
    centroid_df, centroid_matrix, features = load_centroids(model, args.embedding_dir, clinical_groups)
    status["n_classes"] = int(len(centroid_df))
    status["embedding_dim"] = int(len(features))
    write_input_check(output_dir, centroid_df, features, pairwise_path, image_embedding_path, image_metadata_path)

    hierarchical_labels = None
    kmeans_labels = None
    try:
        _, hierarchical_labels = run_hierarchical(model, centroid_df, centroid_matrix, output_dir)
        status["hierarchical_success"] = True
    except Exception as exc:
        error_messages.append(f"hierarchical: {type(exc).__name__}: {exc}")

    try:
        kmeans_labels = run_kmeans(model, centroid_df, centroid_matrix, output_dir)
        status["kmeans_success"] = True
    except Exception as exc:
        error_messages.append(f"kmeans: {type(exc).__name__}: {exc}")

    if hierarchical_labels is not None and kmeans_labels is not None:
        try:
            compute_clinical_consistency(model, hierarchical_labels, kmeans_labels, output_dir)
            status["clinical_consistency_success"] = True
        except Exception as exc:
            error_messages.append(f"clinical_consistency: {type(exc).__name__}: {exc}")

    pairwise_df = None
    try:
        pairwise_df = load_pairwise_table(model, args.similarity_dir)
        status["n_pairwise_pairs"] = int(len(pairwise_df))
    except Exception as exc:
        error_messages.append(f"load_pairwise: {type(exc).__name__}: {exc}")

    if pairwise_df is not None:
        try:
            summarize_within_between(model, pairwise_df, output_dir)
            status["within_between_similarity_success"] = True
        except Exception as exc:
            error_messages.append(f"within_between_similarity: {type(exc).__name__}: {exc}")

        try:
            top_disease_pairs(model, pairwise_df, output_dir)
            status["top_pairs_success"] = True
        except Exception as exc:
            error_messages.append(f"top_pairs: {type(exc).__name__}: {exc}")

        try:
            candidate_network_edges(model, pairwise_df, output_dir)
            status["candidate_network_edges_success"] = True
        except Exception as exc:
            error_messages.append(f"candidate_network_edges: {type(exc).__name__}: {exc}")

    try:
        _, umap_message = disease_2d_coordinates(model, centroid_df, centroid_matrix, output_dir)
        status["disease_2d_coordinates_success"] = True
        if umap_message:
            error_messages.append(umap_message)
    except Exception as exc:
        error_messages.append(f"disease_2d_coordinates: {type(exc).__name__}: {exc}")

    if args.compute_image_level_coordinates:
        try:
            image_level_pca_coordinates(model, args.embedding_dir, output_dir)
            status["image_level_coordinates_computed"] = True
        except Exception as exc:
            error_messages.append(f"image_level_coordinates: {type(exc).__name__}: {exc}")

    status["error_message"] = " | ".join(error_messages)
    pd.DataFrame([status]).to_csv(output_dir / "primary_structure_discovery_summary.csv", index=False)
    print(f"Saved Step 5 outputs to: {output_dir}", flush=True)
    if status["error_message"]:
        print(f"Notes/errors: {status['error_message']}", flush=True)


if __name__ == "__main__":
    main()
