from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True

SEED = 42
IMAGE_SIZE = 224
PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
DEFAULT_CHECKPOINT = PROJECT_DIR / "results" / "classification" / "checkpoints" / "mobilenet_v3_best.pth"
DEFAULT_MAIN_PAIRWISE = PROJECT_DIR / "results" / "similarity" / "mobilenet_v3" / "mobilenet_v3_pairwise_similarity_table.csv"
DEFAULT_GROUP_CSV = PROJECT_DIR / "results" / "data_audit" / "clinical_group_mapping.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "results" / "cross_dataset_structure"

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

IMAGE_ID_COLUMNS = ["image_id", "image", "filename", "file_name", "isic_id", "lesion_id"]
LABEL_COLUMNS = [
    "dx",
    "diagnosis_3",
    "diagnosis_2",
    "diagnosis",
    "label",
    "class",
    "benign_malignant",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SIMILARITY_METRICS = ["cosine_similarity", "euclidean_inverse_similarity", "euclidean_minmax_similarity"]
TOP_K_VALUES = [5, 10, 15, 20]

LABEL_MAPPING = {
    "nv": ("Nevus", "HAM/ISIC code mapping"),
    "mel": ("Melanoma", "HAM/ISIC code mapping"),
    "bkl": ("Pigmented Benign Keratosis", "mapped as Pigmented Benign Keratosis proxy"),
    "bcc": ("Basal Cell Carcinoma", "HAM/ISIC code mapping"),
    "akiec": ("Actinic Keratosis", "HAM/ISIC code mapping"),
    "vasc": ("Vascular Lesion", "HAM/ISIC code mapping"),
    "df": ("Dermatofibroma", "HAM/ISIC code mapping"),
    "nevus": ("Nevus", "full-name mapping"),
    "melanoma": ("Melanoma", "full-name mapping"),
    "benign keratosis": ("Pigmented Benign Keratosis", "mapped as Pigmented Benign Keratosis proxy"),
    "benign keratosis-like lesions": ("Pigmented Benign Keratosis", "mapped as Pigmented Benign Keratosis proxy"),
    "basal cell carcinoma": ("Basal Cell Carcinoma", "full-name mapping"),
    "actinic keratosis": ("Actinic Keratosis", "full-name mapping"),
    "solar or actinic keratosis": ("Actinic Keratosis", "mapped as Actinic Keratosis proxy"),
    "squamous cell carcinoma": ("Squamous Cell Carcinoma", "full-name mapping"),
    "squamous cell carcinoma, nos": ("Squamous Cell Carcinoma", "mapped as Squamous Cell Carcinoma proxy"),
    "melanoma, nos": ("Melanoma", "mapped as Melanoma proxy"),
    "melanoma metastasis": ("Melanoma", "mapped as Melanoma proxy"),
    "seborrheic keratosis": ("Seborrheic Keratosis", "full-name mapping"),
    "vascular lesion": ("Vascular Lesion", "full-name mapping"),
    "dermatofibroma": ("Dermatofibroma", "full-name mapping"),
}


class ExternalImageDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, transform: transforms.Compose):
        self.manifest = manifest.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int):
        row = self.manifest.iloc[idx]
        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")
        return self.transform(image), idx


class MobileNetV3FeatureExtractor(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.model.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.model.classifier[:-1](x)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def load_clinical_groups(path: Path) -> dict[str, str]:
    if not path.exists():
        return CLINICAL_GROUP_FALLBACK.copy()
    df = pd.read_csv(path)
    if {"disease_label", "clinical_group"}.issubset(df.columns):
        df = df.copy()
        df["disease_label"] = df["disease_label"].replace({"Dermato Fibroma": "Dermatofibroma"})
        return dict(zip(df["disease_label"], df["clinical_group"]))
    return CLINICAL_GROUP_FALLBACK.copy()


def build_mobilenet_v3(num_classes: int = 15) -> nn.Module:
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model = build_mobilenet_v3(len(DISEASE_LABELS))
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def find_metadata(dataset_dir: Path) -> Path:
    direct = dataset_dir / "metadata.csv"
    if direct.exists():
        return direct
    matches = sorted(dataset_dir.rglob("metadata.csv"))
    if not matches:
        matches = sorted(dataset_dir.rglob("*metadata*.csv"))
    if not matches:
        raise FileNotFoundError(f"metadata.csv not found under {dataset_dir}")
    return matches[0]


def choose_column(columns: list[str], candidates: list[str], kind: str) -> str:
    lower_map = {c.lower().strip(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    raise ValueError(f"Could not identify {kind} column. Available columns: {columns}")


def scan_images(dataset_dir: Path) -> dict[str, Path]:
    image_map = {}
    for path in dataset_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            image_map[path.name.lower()] = path
            image_map[path.stem.lower()] = path
    return image_map


def normalize_label(value: object) -> str:
    return str(value).strip().lower().replace("_", " ").replace("-", " ")


def map_label(value: object) -> tuple[str | None, str]:
    key = normalize_label(value)
    if key in LABEL_MAPPING:
        return LABEL_MAPPING[key]
    return None, "unmapped external label"


def match_image_path(image_value: object, image_map: dict[str, Path]) -> Path | None:
    raw = str(image_value).strip()
    keys = [raw.lower(), Path(raw).name.lower(), Path(raw).stem.lower()]
    for ext in IMAGE_EXTENSIONS:
        keys.append(f"{raw}{ext}".lower())
        keys.append(f"{Path(raw).stem}{ext}".lower())
    for key in keys:
        if key in image_map:
            return image_map[key]
    return None


def metadata_and_manifest(
    dataset_name: str,
    dataset_dir: Path,
    output_dir: Path,
    clinical_groups: dict[str, str],
) -> tuple[pd.DataFrame, dict]:
    dataset_output = output_dir / dataset_name
    dataset_output.mkdir(parents=True, exist_ok=True)
    metadata_path = find_metadata(dataset_dir)
    metadata = pd.read_csv(metadata_path)
    image_col = choose_column(list(metadata.columns), IMAGE_ID_COLUMNS, "image id / filename")
    label_col = choose_column(list(metadata.columns), LABEL_COLUMNS, "diagnosis / label")
    image_map = scan_images(dataset_dir)

    rows = []
    for _, row in metadata.iterrows():
        image_path = match_image_path(row[image_col], image_map)
        mapped_class, note = map_label(row[label_col])
        rows.append(
            {
                "dataset_name": dataset_name,
                "image_id": str(row[image_col]),
                "image_path": str(image_path) if image_path else "",
                "file_name": image_path.name if image_path else "",
                "original_label": row[label_col],
                "mapped_class_name": mapped_class,
                "clinical_group": clinical_groups.get(mapped_class, "") if mapped_class else "",
                "mapping_note": note,
            }
        )
    mapped = pd.DataFrame(rows)

    label_summary = (
        mapped.groupby(["original_label", "mapped_class_name", "mapping_note"], dropna=False)
        .size()
        .reset_index(name="n_images")
    )
    label_summary.insert(0, "dataset_name", dataset_name)
    label_summary["usable_for_external_validation"] = label_summary["mapped_class_name"].notna()
    label_summary.to_csv(dataset_output / f"{dataset_name}_label_mapping_summary.csv", index=False)

    manifest = mapped[
        (mapped["image_path"] != "")
        & mapped["mapped_class_name"].notna()
        & mapped["image_path"].map(lambda p: Path(p).exists())
    ].copy()
    manifest.to_csv(dataset_output / f"{dataset_name}_external_image_manifest.csv", index=False)

    audit = {
        "dataset_name": dataset_name,
        "dataset_dir": str(dataset_dir),
        "metadata_path": str(metadata_path),
        "n_metadata_rows": int(len(metadata)),
        "n_images_found": int(len({str(p) for p in image_map.values()})),
        "n_matched_images": int((mapped["image_path"] != "").sum()),
        "image_id_column": image_col,
        "label_column": label_col,
        "label_values_original": ";".join(sorted(map(str, metadata[label_col].dropna().unique()))),
        "audit_success": True,
        "error_message": "",
    }
    pd.DataFrame([audit]).to_csv(dataset_output / f"{dataset_name}_metadata_audit.csv", index=False)
    return manifest, audit


def make_loader(manifest: pd.DataFrame, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    effective_workers = num_workers
    if device.type in {"mps", "cpu"} and num_workers > 0:
        print(f"Using {device.type}; setting num_workers=0 to avoid macOS file-handle issues.", flush=True)
        effective_workers = 0
    return DataLoader(
        ExternalImageDataset(manifest, get_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=effective_workers,
        pin_memory=device.type == "cuda",
    )


def extract_embeddings(
    dataset_name: str,
    manifest: pd.DataFrame,
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    output_dir: Path,
) -> tuple[np.ndarray, pd.DataFrame]:
    dataset_output = output_dir / dataset_name
    extractor = MobileNetV3FeatureExtractor(model).to(device)
    extractor.eval()
    loader = make_loader(manifest, batch_size, num_workers, device)
    batches, indices = [], []
    with torch.no_grad():
        for images, batch_indices in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            features = extractor(images)
            batches.append(features.detach().cpu().numpy().astype(np.float32))
            indices.extend(batch_indices.numpy().tolist())
    embeddings = np.concatenate(batches, axis=0)
    metadata = manifest.iloc[indices].reset_index(drop=True).copy()
    class_index = {label: idx for idx, label in enumerate(DISEASE_LABELS)}
    metadata["model"] = "mobilenet_v3"
    metadata["class_index_in_main_dataset"] = metadata["mapped_class_name"].map(class_index).astype(int)
    cols = [
        "dataset_name",
        "model",
        "image_id",
        "image_path",
        "file_name",
        "original_label",
        "mapped_class_name",
        "class_index_in_main_dataset",
        "clinical_group",
        "mapping_note",
    ]
    np.save(dataset_output / f"{dataset_name}_mobilenet_v3_external_embeddings.npy", embeddings)
    metadata[cols].to_csv(dataset_output / f"{dataset_name}_mobilenet_v3_external_embedding_metadata.csv", index=False)
    return embeddings, metadata


def compute_centroids(
    dataset_name: str,
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    min_images_per_class: int,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, meta_rows = [], []
    for class_name, part in metadata.groupby("mapped_class_name", sort=False):
        idx = part.index.to_numpy()
        n_images = int(len(idx))
        included = n_images >= min_images_per_class
        centroid = embeddings[idx].mean(axis=0) if included else None
        base = {
            "dataset_name": dataset_name,
            "model": "mobilenet_v3",
            "mapped_class_name": class_name,
            "class_index_in_main_dataset": int(part["class_index_in_main_dataset"].iloc[0]),
            "clinical_group": part["clinical_group"].iloc[0],
            "n_images": n_images,
        }
        meta_rows.append({**base, "embedding_dim": int(embeddings.shape[1]), "included_in_cross_dataset_analysis": bool(included)})
        if included and centroid is not None:
            rows.append({**base, **{f"feature_{i}": float(v) for i, v in enumerate(centroid)}})

    dataset_output = output_dir / dataset_name
    centroids = pd.DataFrame(rows).sort_values("class_index_in_main_dataset").reset_index(drop=True)
    centroid_meta = pd.DataFrame(meta_rows).sort_values("class_index_in_main_dataset").reset_index(drop=True)
    centroids.to_csv(dataset_output / f"{dataset_name}_mobilenet_v3_external_disease_centroids.csv", index=False)
    centroid_meta.to_csv(dataset_output / f"{dataset_name}_mobilenet_v3_external_disease_centroid_metadata.csv", index=False)
    return centroids, centroid_meta


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("feature_")]
    return sorted(cols, key=lambda c: int(c.split("_", 1)[1]))


def minmax_similarity(distance_matrix: np.ndarray) -> np.ndarray:
    n = distance_matrix.shape[0]
    offdiag = distance_matrix[~np.eye(n, dtype=bool)]
    d_min, d_max = float(offdiag.min()), float(offdiag.max())
    if np.isclose(d_min, d_max):
        sim = np.ones_like(distance_matrix)
    else:
        sim = 1.0 - ((distance_matrix - d_min) / (d_max - d_min))
    np.fill_diagonal(sim, 1.0)
    return sim


def save_matrix(matrix: np.ndarray, labels: list[str], path: Path) -> None:
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(path)


def compute_similarity(dataset_name: str, centroids: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    if len(centroids) < 2:
        raise ValueError(f"{dataset_name}: fewer than 2 mapped classes after min_images_per_class filtering.")
    labels = centroids["mapped_class_name"].tolist()
    groups = dict(zip(centroids["mapped_class_name"], centroids["clinical_group"]))
    x = centroids[feature_columns(centroids)].to_numpy(dtype=np.float64)
    cosine = cosine_similarity(x)
    distance = cdist(x, x, metric="euclidean")
    inverse = 1.0 / (1.0 + distance)
    np.fill_diagonal(inverse, 1.0)
    minmax = minmax_similarity(distance)

    dataset_output = output_dir / dataset_name
    save_matrix(cosine, labels, dataset_output / f"{dataset_name}_cosine_similarity_matrix.csv")
    save_matrix(distance, labels, dataset_output / f"{dataset_name}_euclidean_distance_matrix.csv")
    save_matrix(inverse, labels, dataset_output / f"{dataset_name}_euclidean_inverse_similarity_matrix.csv")
    save_matrix(minmax, labels, dataset_output / f"{dataset_name}_euclidean_minmax_similarity_matrix.csv")

    rows = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            rows.append(
                {
                    "dataset_name": dataset_name,
                    "model": "mobilenet_v3",
                    "disease_i": labels[i],
                    "disease_j": labels[j],
                    "clinical_group_i": groups[labels[i]],
                    "clinical_group_j": groups[labels[j]],
                    "same_clinical_group": bool(groups[labels[i]] == groups[labels[j]]),
                    "cosine_similarity": float(cosine[i, j]),
                    "euclidean_distance": float(distance[i, j]),
                    "euclidean_inverse_similarity": float(inverse[i, j]),
                    "euclidean_minmax_similarity": float(minmax[i, j]),
                }
            )
    pairwise = pd.DataFrame(rows)
    pairwise.to_csv(dataset_output / f"{dataset_name}_pairwise_similarity_table.csv", index=False)
    return pairwise


def canonical_pair(a: str, b: str) -> str:
    order = {label: idx for idx, label in enumerate(DISEASE_LABELS)}
    x, y = sorted([a, b], key=lambda d: order[d])
    return f"{x} || {y}"


def prepare_pairwise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pair_id"] = [canonical_pair(a, b) for a, b in zip(df["disease_i"], df["disease_j"])]
    return df


def compare_with_main(dataset_name: str, external: pd.DataFrame, main_pairwise_path: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = prepare_pairwise(pd.read_csv(main_pairwise_path))
    external = prepare_pairwise(external)
    shared_diseases = sorted(set(external["disease_i"]).union(set(external["disease_j"])), key=DISEASE_LABELS.index)
    shared_pairs = set(external["pair_id"])
    main_shared = main[main["pair_id"].isin(shared_pairs)].set_index("pair_id")
    ext_shared = external.set_index("pair_id").loc[main_shared.index]

    corr_rows = []
    for metric in SIMILARITY_METRICS:
        x = main_shared[metric].to_numpy(dtype=float)
        y = ext_shared[metric].to_numpy(dtype=float)
        pr = pearsonr(x, y) if len(x) >= 2 else (np.nan, np.nan)
        sr = spearmanr(x, y) if len(x) >= 2 else (np.nan, np.nan)
        corr_rows.append(
            {
                "dataset_name": dataset_name,
                "metric": metric,
                "n_shared_diseases": int(len(shared_diseases)),
                "n_shared_pairs": int(len(shared_pairs)),
                "pearson_r": float(pr.statistic if hasattr(pr, "statistic") else pr[0]),
                "pearson_p": float(pr.pvalue if hasattr(pr, "pvalue") else pr[1]),
                "spearman_r": float(sr.statistic if hasattr(sr, "statistic") else sr[0]),
                "spearman_p": float(sr.pvalue if hasattr(sr, "pvalue") else sr[1]),
            }
        )
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(output_dir / dataset_name / f"{dataset_name}_main_external_similarity_correlation.csv", index=False)

    overlap_rows, reproducible_rows = [], []
    for metric in SIMILARITY_METRICS:
        for top_k in TOP_K_VALUES:
            effective_k = min(top_k, len(shared_pairs))
            main_top = set(main_shared.sort_values(metric, ascending=False).head(effective_k).index)
            ext_top = set(ext_shared.sort_values(metric, ascending=False).head(effective_k).index)
            overlap = main_top & ext_top
            union = main_top | ext_top
            overlap_rows.append(
                {
                    "dataset_name": dataset_name,
                    "metric": metric,
                    "top_k": int(top_k),
                    "effective_k": int(effective_k),
                    "n_shared_diseases": int(len(shared_diseases)),
                    "n_shared_pairs": int(len(shared_pairs)),
                    "n_overlap": int(len(overlap)),
                    "n_union": int(len(union)),
                    "jaccard_overlap": float(len(overlap) / len(union)) if union else np.nan,
                }
            )
            for pair_id in sorted(overlap):
                main_row = main_shared.loc[pair_id]
                ext_row = ext_shared.loc[pair_id]
                reproducible_rows.append(
                    {
                        "dataset_name": dataset_name,
                        "metric": metric,
                        "top_k": int(top_k),
                        "disease_i": main_row["disease_i"],
                        "disease_j": main_row["disease_j"],
                        "clinical_group_i": main_row["clinical_group_i"],
                        "clinical_group_j": main_row["clinical_group_j"],
                        "same_clinical_group": bool(main_row["same_clinical_group"]),
                        "main_similarity": float(main_row[metric]),
                        "external_similarity": float(ext_row[metric]),
                        "reproducible_in_external_dataset": True,
                    }
                )
    overlap_df = pd.DataFrame(overlap_rows)
    repro_df = pd.DataFrame(reproducible_rows)
    overlap_df.to_csv(output_dir / dataset_name / f"{dataset_name}_topk_overlap_with_main.csv", index=False)
    repro_df.to_csv(output_dir / dataset_name / f"{dataset_name}_reproducible_pairs.csv", index=False)
    return corr, repro_df


def merge_reproducible_pairs(output_dir: Path) -> None:
    frames = []
    for dataset_name in ["ham10000", "bcn20000"]:
        path = output_dir / dataset_name / f"{dataset_name}_reproducible_pairs.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        pd.DataFrame().to_csv(output_dir / "cross_dataset_reproducible_pairs_summary.csv", index=False)
        return
    df = pd.concat(frames, ignore_index=True)
    df["pair_id"] = [canonical_pair(a, b) for a, b in zip(df["disease_i"], df["disease_j"])]
    rows = []
    available = sorted(df["dataset_name"].unique())
    for (pair_id, metric, top_k), part in df.groupby(["pair_id", "metric", "top_k"], sort=False):
        datasets = set(part["dataset_name"])
        first = part.iloc[0]
        rows.append(
            {
                "disease_i": first["disease_i"],
                "disease_j": first["disease_j"],
                "metric": metric,
                "top_k": int(top_k),
                "reproducible_in_ham10000": bool("ham10000" in datasets),
                "reproducible_in_bcn20000": bool("bcn20000" in datasets),
                "n_external_datasets_reproduced": int(len(datasets)),
                "reproduced_in_any_external_dataset": bool(len(datasets) > 0),
                "reproduced_in_all_available_external_datasets": bool(set(available).issubset(datasets)),
                "main_similarity_mean": float(part["main_similarity"].mean()),
                "external_similarity_mean": float(part["external_similarity"].mean()),
                "clinical_group_i": first["clinical_group_i"],
                "clinical_group_j": first["clinical_group_j"],
                "same_clinical_group": bool(first["same_clinical_group"]),
            }
        )
    pd.DataFrame(rows).to_csv(output_dir / "cross_dataset_reproducible_pairs_summary.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-dataset disease structure filtering with MobileNetV3.")
    parser.add_argument("--ham_dir", type=Path, required=True)
    parser.add_argument("--bcn_dir", type=Path, required=True)
    parser.add_argument("--model", default="mobilenet_v3")
    parser.add_argument("--checkpoint_path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--main_pairwise_path", type=Path, default=DEFAULT_MAIN_PAIRWISE)
    parser.add_argument("--clinical_group_csv", type=Path, default=DEFAULT_GROUP_CSV)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--min_images_per_class", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model != "mobilenet_v3":
        raise ValueError("Step 7 only supports --model mobilenet_v3")
    set_seed(SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "cross_dataset_structure_filtering_config.json").open("w") as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=2)

    device = get_device()
    model = load_model(args.checkpoint_path, device)
    clinical_groups = load_clinical_groups(args.clinical_group_csv)
    summary_rows = []

    for dataset_name, dataset_dir in [("ham10000", args.ham_dir), ("bcn20000", args.bcn_dir)]:
        status = {
            "dataset_name": dataset_name,
            "n_images_found": "",
            "n_images_matched_to_metadata": "",
            "n_images_used": "",
            "n_mapped_classes": "",
            "n_shared_diseases": "",
            "n_shared_pairs": "",
            "embedding_dim": "",
            "centroid_success": False,
            "similarity_success": False,
            "main_external_comparison_success": False,
            "reproducible_pair_filtering_success": False,
            "error_message": "",
        }
        errors = []
        try:
            manifest, audit = metadata_and_manifest(dataset_name, dataset_dir, args.output_dir, clinical_groups)
            status["n_images_found"] = audit["n_images_found"]
            status["n_images_matched_to_metadata"] = audit["n_matched_images"]
            status["n_images_used"] = int(len(manifest))
            status["n_mapped_classes"] = int(manifest["mapped_class_name"].nunique()) if len(manifest) else 0
            embeddings, metadata = extract_embeddings(
                dataset_name, manifest, model, device, args.batch_size, args.num_workers, args.output_dir
            )
            status["embedding_dim"] = int(embeddings.shape[1])
            centroids, centroid_meta = compute_centroids(
                dataset_name, embeddings, metadata, args.min_images_per_class, args.output_dir
            )
            status["centroid_success"] = True
            status["n_shared_diseases"] = int(len(centroids))
            pairwise = compute_similarity(dataset_name, centroids, args.output_dir)
            status["similarity_success"] = True
            status["n_shared_pairs"] = int(len(pairwise))
            compare_with_main(dataset_name, pairwise, args.main_pairwise_path, args.output_dir)
            status["main_external_comparison_success"] = True
            status["reproducible_pair_filtering_success"] = True
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        status["error_message"] = " | ".join(errors)
        summary_rows.append(status)

    merge_reproducible_pairs(args.output_dir)
    pd.DataFrame(summary_rows).to_csv(args.output_dir / "cross_dataset_structure_filtering_summary.csv", index=False)
    print(f"Saved Step 7 outputs to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
