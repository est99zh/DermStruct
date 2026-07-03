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
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True

SEED = 42
IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 32

PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
DEFAULT_SPLIT_CSV = PROJECT_DIR / "results" / "data_audit" / "train_val_test_split.csv"
DEFAULT_GROUP_CSV = PROJECT_DIR / "results" / "data_audit" / "clinical_group_mapping.csv"
DEFAULT_CHECKPOINT_DIR = PROJECT_DIR / "results" / "classification" / "checkpoints"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "results" / "embeddings"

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

DISPLAY_NAMES = {
    "mobilenet_v3": "MobileNetV3",
    "densenet121": "DenseNet121",
    "efficientnet_b0": "EfficientNetB0",
    "resnet50": "ResNet50",
    "mobilenet_v2": "MobileNetV2",
}


class TestImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: transforms.Compose):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = Path(row["image_path"])
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        image = self.transform(image)
        return image, idx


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


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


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


def replace_classifier(model_name: str, model: nn.Module, num_classes: int) -> nn.Module:
    if model_name == "mobilenet_v3":
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif model_name == "densenet121":
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    elif model_name == "efficientnet_b0":
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == "mobilenet_v2":
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


def build_model(model_name: str, num_classes: int) -> nn.Module:
    constructors = {
        "mobilenet_v3": models.mobilenet_v3_large,
        "densenet121": models.densenet121,
        "efficientnet_b0": models.efficientnet_b0,
        "resnet50": models.resnet50,
        "mobilenet_v2": models.mobilenet_v2,
    }
    model = constructors[model_name](weights=None)
    return replace_classifier(model_name, model, num_classes)


def load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> dict:
    del device
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    return checkpoint if isinstance(checkpoint, dict) else {}


class PenultimateFeatureExtractor(nn.Module):
    def __init__(self, model_name: str, model: nn.Module):
        super().__init__()
        self.model_name = model_name
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_name == "resnet50":
            x = self.model.conv1(x)
            x = self.model.bn1(x)
            x = self.model.relu(x)
            x = self.model.maxpool(x)
            x = self.model.layer1(x)
            x = self.model.layer2(x)
            x = self.model.layer3(x)
            x = self.model.layer4(x)
            x = self.model.avgpool(x)
            return torch.flatten(x, 1)

        if self.model_name == "densenet121":
            x = self.model.features(x)
            x = F.relu(x, inplace=False)
            x = F.adaptive_avg_pool2d(x, (1, 1))
            return torch.flatten(x, 1)

        if self.model_name in {"mobilenet_v2", "mobilenet_v3", "efficientnet_b0"}:
            x = self.model.features(x)
            x = F.adaptive_avg_pool2d(x, (1, 1))
            x = torch.flatten(x, 1)
            return self.model.classifier[:-1](x)

        raise ValueError(f"Unsupported model for feature extraction: {self.model_name}")


def validate_and_prepare_split(split_csv: Path, group_csv: Path, split_name: str) -> pd.DataFrame:
    if not split_csv.exists():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")
    split_df = pd.read_csv(split_csv)
    required = {"image_path", "split", "disease_label"}
    missing = sorted(required - set(split_df.columns))
    if missing:
        raise ValueError(f"Split CSV is missing required columns: {missing}")

    split_df = split_df.copy()
    split_df["disease_label"] = split_df["disease_label"].replace({"Dermato Fibroma": "Dermatofibroma"})
    split_df["split"] = split_df["split"].replace({"val": "validation", "valid": "validation"})

    unknown_labels = sorted(set(split_df["disease_label"]) - set(DISEASE_LABELS))
    if unknown_labels:
        raise ValueError(f"Unknown disease labels in split CSV: {unknown_labels}")

    test_df = split_df[split_df["split"] == split_name].copy().reset_index(drop=True)
    if test_df.empty:
        raise ValueError(f"No rows found for split == '{split_name}' in {split_csv}")

    if group_csv.exists():
        group_df = pd.read_csv(group_csv)
        if {"disease_label", "clinical_group"}.issubset(group_df.columns):
            group_map = dict(zip(group_df["disease_label"], group_df["clinical_group"]))
        else:
            group_map = CLINICAL_GROUP_FALLBACK.copy()
    else:
        group_map = CLINICAL_GROUP_FALLBACK.copy()

    if "clinical_group" not in test_df.columns:
        test_df["clinical_group"] = test_df["disease_label"].map(group_map)
    else:
        test_df["clinical_group"] = test_df["clinical_group"].fillna(test_df["disease_label"].map(group_map))

    label_to_idx = {label: idx for idx, label in enumerate(DISEASE_LABELS)}
    test_df["class_name"] = test_df["disease_label"]
    test_df["class_index"] = test_df["class_name"].map(label_to_idx)
    test_df["file_name"] = test_df["image_path"].map(lambda p: Path(p).name)

    missing_paths = [p for p in test_df["image_path"] if not Path(p).exists()]
    if missing_paths:
        preview = "\n".join(missing_paths[:5])
        raise FileNotFoundError(f"{len(missing_paths)} image files are missing. First examples:\n{preview}")

    missing_groups = sorted(test_df.loc[test_df["clinical_group"].isna(), "class_name"].unique())
    if missing_groups:
        raise ValueError(f"Missing clinical group mapping for classes: {missing_groups}")

    return test_df


def make_loader(test_df: pd.DataFrame, batch_size: int, num_workers: int, device: torch.device) -> DataLoader:
    effective_num_workers = num_workers
    if device.type in {"mps", "cpu"} and num_workers > 0:
        print(
            f"Using {device.type}; setting num_workers=0 to avoid macOS file-handle issues.",
            flush=True,
        )
        effective_num_workers = 0

    return DataLoader(
        TestImageDataset(test_df, get_eval_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=effective_num_workers,
        pin_memory=device.type == "cuda",
    )


def extract_embeddings(
    model_name: str,
    test_df: pd.DataFrame,
    checkpoint_dir: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> dict:
    checkpoint_path = checkpoint_dir / f"{model_name}_best.pth"
    model_output_dir = output_dir / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = build_model(model_name, len(DISEASE_LABELS))
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    model.to(device)
    model.eval()
    extractor = PenultimateFeatureExtractor(model_name, model).to(device)
    extractor.eval()

    loader = make_loader(test_df, batch_size, num_workers, device)
    embedding_batches = []
    row_indices = []

    with torch.no_grad():
        for images, indices in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            features = extractor(images)
            embedding_batches.append(features.detach().cpu().numpy().astype(np.float32))
            row_indices.extend(indices.numpy().tolist())

    embeddings = np.concatenate(embedding_batches, axis=0)
    ordered_df = test_df.iloc[row_indices].reset_index(drop=True)
    embedding_dim = int(embeddings.shape[1])

    np.save(model_output_dir / f"{model_name}_test_embeddings.npy", embeddings)

    metadata_cols = [
        "model",
        "image_path",
        "file_name",
        "split",
        "class_name",
        "class_index",
        "clinical_group",
    ]
    metadata_df = ordered_df.copy()
    metadata_df["model"] = model_name
    metadata_df[metadata_cols].to_csv(
        model_output_dir / f"{model_name}_test_embedding_metadata.csv",
        index=False,
    )

    centroid_rows = []
    centroid_meta_rows = []
    for class_name in DISEASE_LABELS:
        mask = metadata_df["class_name"].to_numpy() == class_name
        n_images = int(mask.sum())
        if n_images == 0:
            continue
        centroid = embeddings[mask].mean(axis=0)
        class_index = int(metadata_df.loc[mask, "class_index"].iloc[0])
        clinical_group = str(metadata_df.loc[mask, "clinical_group"].iloc[0])
        base = {
            "model": model_name,
            "class_name": class_name,
            "class_index": class_index,
            "clinical_group": clinical_group,
            "n_images": n_images,
        }
        centroid_rows.append(
            {
                **base,
                **{f"feature_{i}": float(value) for i, value in enumerate(centroid)},
            }
        )
        centroid_meta_rows.append({**base, "embedding_dim": embedding_dim})

    pd.DataFrame(centroid_rows).to_csv(
        model_output_dir / f"{model_name}_disease_centroids.csv",
        index=False,
    )
    pd.DataFrame(centroid_meta_rows).to_csv(
        model_output_dir / f"{model_name}_disease_centroid_metadata.csv",
        index=False,
    )

    label_order = checkpoint.get("label_order", DISEASE_LABELS) if isinstance(checkpoint, dict) else DISEASE_LABELS
    if list(label_order) != DISEASE_LABELS:
        print(
            f"Warning: checkpoint label_order differs from current DISEASE_LABELS for {model_name}.",
            flush=True,
        )

    return {
        "model": model_name,
        "split": str(ordered_df["split"].iloc[0]),
        "n_images": int(len(ordered_df)),
        "n_classes": int(ordered_df["class_name"].nunique()),
        "embedding_dim": embedding_dim,
        "checkpoint_path": str(checkpoint_path),
        "extraction_success": True,
        "error_message": "",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract test-set image embeddings and disease centroids from trained CNN checkpoints."
    )
    parser.add_argument("--models", nargs="*", default=None, help="Models to process.")
    parser.add_argument("--split", default="test", help="Split to extract. Default: test.")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--split_csv", type=Path, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--clinical_group_csv", type=Path, default=DEFAULT_GROUP_CSV)
    parser.add_argument("--checkpoint_dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)
    device = get_device()
    model_names = normalize_model_names(args.models)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    test_df = validate_and_prepare_split(args.split_csv, args.clinical_group_csv, args.split)

    config = {
        "seed": SEED,
        "device": str(device),
        "models": model_names,
        "split": args.split,
        "batch_size": args.batch_size,
        "num_workers_requested": args.num_workers,
        "split_csv": str(args.split_csv),
        "clinical_group_csv": str(args.clinical_group_csv),
        "checkpoint_dir": str(args.checkpoint_dir),
        "output_dir": str(args.output_dir),
        "note": "No figures, similarity analysis, clustering, UMAP, t-SNE, dendrograms, or network outputs are generated by this script.",
    }
    with (args.output_dir / "embedding_extraction_config.json").open("w") as f:
        json.dump(config, f, indent=2)

    print(f"Device: {device}", flush=True)
    print(f"Split: {args.split} | images: {len(test_df)} | classes: {test_df['class_name'].nunique()}", flush=True)
    print(f"Models: {', '.join(model_names)}", flush=True)

    summary_rows = []
    for model_name in model_names:
        print(f"\nExtracting embeddings: {DISPLAY_NAMES[model_name]} ({model_name})", flush=True)
        try:
            result = extract_embeddings(
                model_name=model_name,
                test_df=test_df,
                checkpoint_dir=args.checkpoint_dir,
                output_dir=args.output_dir,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            print(
                f"{model_name}: success | n_images={result['n_images']} | embedding_dim={result['embedding_dim']}",
                flush=True,
            )
        except Exception as exc:
            result = {
                "model": model_name,
                "split": args.split,
                "n_images": int(len(test_df)),
                "n_classes": int(test_df["class_name"].nunique()),
                "embedding_dim": "",
                "checkpoint_path": str(args.checkpoint_dir / f"{model_name}_best.pth"),
                "extraction_success": False,
                "error_message": f"{type(exc).__name__}: {exc}",
            }
            print(f"{model_name}: failed | {result['error_message']}", flush=True)
        summary_rows.append(result)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.output_dir / "embedding_extraction_summary.csv", index=False)
    print(f"\nSaved summary: {args.output_dir / 'embedding_extraction_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
