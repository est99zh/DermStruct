from __future__ import annotations

import argparse
import errno
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ImageFile.LOAD_TRUNCATED_IMAGES = True

SEED = 42
IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 32
FALLBACK_BATCH_SIZE = 16
DEFAULT_EPOCHS = 30
PATIENCE = 6
LEARNING_RATE = 1e-4

PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
DEFAULT_SPLIT_CSV = PROJECT_DIR / "results" / "data_audit" / "train_val_test_split.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "results" / "classification"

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

MODEL_ALIASES = {
    "mobilenet_v2": "MobileNetV2",
    "mobilenetv2": "MobileNetV2",
    "MobileNetV2": "MobileNetV2",
    "mobilenet_v3": "MobileNetV3",
    "mobilenetv3": "MobileNetV3",
    "MobileNetV3": "MobileNetV3",
    "resnet50": "ResNet50",
    "ResNet50": "ResNet50",
    "densenet121": "DenseNet121",
    "DenseNet121": "DenseNet121",
    "efficientnet_b0": "EfficientNetB0",
    "efficientnetb0": "EfficientNetB0",
    "EfficientNetB0": "EfficientNetB0",
    "convnext_tiny": "ConvNeXtTiny",
    "convnext-tiny": "ConvNeXtTiny",
    "ConvNeXt-Tiny": "ConvNeXtTiny",
    "ConvNeXtTiny": "ConvNeXtTiny",
    "vit_b_16": "ViT_B16",
    "vit-b-16": "ViT_B16",
    "ViT-B/16": "ViT_B16",
    "ViT_B16": "ViT_B16",
    "swin_t": "SwinTiny",
    "swin-tiny": "SwinTiny",
    "Swin-Tiny": "SwinTiny",
    "SwinTiny": "SwinTiny",
}

MODEL_ORDER = [
    "MobileNetV2",
    "MobileNetV3",
    "ResNet50",
    "DenseNet121",
    "EfficientNetB0",
    "ConvNeXtTiny",
    "ViT_B16",
    "SwinTiny",
]

DISPLAY_NAMES = {
    "MobileNetV2": "MobileNetV2",
    "MobileNetV3": "MobileNetV3",
    "ResNet50": "ResNet50",
    "DenseNet121": "DenseNet121",
    "EfficientNetB0": "EfficientNetB0",
    "ConvNeXtTiny": "ConvNeXt-Tiny",
    "ViT_B16": "ViT-B/16",
    "SwinTiny": "Swin-Tiny",
}

ARCHITECTURE_TYPES = {
    "MobileNetV2": "lightweight_cnn",
    "MobileNetV3": "lightweight_cnn",
    "ResNet50": "conventional_cnn",
    "DenseNet121": "conventional_cnn",
    "EfficientNetB0": "efficient_cnn",
    "ConvNeXtTiny": "modern_cnn",
    "ViT_B16": "transformer",
    "SwinTiny": "transformer",
}

FILE_STEMS = {
    "MobileNetV2": "mobilenet_v2",
    "MobileNetV3": "mobilenet_v3",
    "ResNet50": "resnet50",
    "DenseNet121": "densenet121",
    "EfficientNetB0": "efficientnet_b0",
    "ConvNeXtTiny": "convnext_tiny",
    "ViT_B16": "vit_b_16",
    "SwinTiny": "swin_t",
}


@dataclass
class TrainResult:
    model_key: str
    display_name: str
    architecture_type: str
    pretrained_used: bool
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    best_val_loss: float
    best_epoch: int


class SkinDiseaseDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_to_idx: dict[str, int], transform=None):
        self.df = df.reset_index(drop=True)
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image_path = Path(row["image_path"])
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label_idx = self.label_to_idx[row["disease_label"]]
        return image, label_idx, str(image_path)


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


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.80, 1.00)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def normalize_model_names(raw_names: list[str] | None) -> list[str]:
    if not raw_names:
        return MODEL_ORDER.copy()
    normalized = []
    for name in raw_names:
        if name not in MODEL_ALIASES:
            valid = ", ".join(sorted(set(MODEL_ALIASES)))
            raise ValueError(f"Unknown model name: {name}. Valid names include: {valid}")
        model_key = MODEL_ALIASES[name]
        if model_key not in normalized:
            normalized.append(model_key)
    return normalized


def replace_classifier(model_key: str, model: nn.Module, num_classes: int) -> nn.Module:
    if model_key == "MobileNetV2":
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_key == "MobileNetV3":
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif model_key == "ResNet50":
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_key == "DenseNet121":
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
    elif model_key == "EfficientNetB0":
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_key == "ConvNeXtTiny":
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
    elif model_key == "ViT_B16":
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
    elif model_key == "SwinTiny":
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model key: {model_key}")
    return model


def freeze_backbone(model_key: str, model: nn.Module) -> nn.Module:
    for param in model.parameters():
        param.requires_grad = False

    if model_key in {"MobileNetV2", "MobileNetV3", "DenseNet121", "EfficientNetB0", "ConvNeXtTiny"}:
        trainable_modules = [model.classifier]
    elif model_key == "ResNet50":
        trainable_modules = [model.fc]
    elif model_key == "ViT_B16":
        trainable_modules = [model.heads]
    elif model_key == "SwinTiny":
        trainable_modules = [model.head]
    else:
        raise ValueError(f"Unsupported model key for freezing: {model_key}")

    for module in trainable_modules:
        for param in module.parameters():
            param.requires_grad = True
    return model


def build_model(model_key: str, num_classes: int, log_file: Path) -> tuple[nn.Module, bool]:
    constructors = {
        "MobileNetV2": (models.mobilenet_v2, "MobileNet_V2_Weights"),
        "MobileNetV3": (models.mobilenet_v3_large, "MobileNet_V3_Large_Weights"),
        "ResNet50": (models.resnet50, "ResNet50_Weights"),
        "DenseNet121": (models.densenet121, "DenseNet121_Weights"),
        "EfficientNetB0": (models.efficientnet_b0, "EfficientNet_B0_Weights"),
        "ConvNeXtTiny": (models.convnext_tiny, "ConvNeXt_Tiny_Weights"),
        "ViT_B16": (models.vit_b_16, "ViT_B_16_Weights"),
        "SwinTiny": (models.swin_t, "Swin_T_Weights"),
    }
    constructor, weights_enum_name = constructors[model_key]
    pretrained_used = False

    try:
        print(f"Loading pretrained weights for {DISPLAY_NAMES[model_key]}...", flush=True)
        weights_enum = getattr(models, weights_enum_name)
        weights = weights_enum.DEFAULT
        model = constructor(weights=weights)
        pretrained_used = True
    except Exception as exc:
        with log_file.open("a") as f:
            f.write(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                f"{DISPLAY_NAMES[model_key]} pretrained load failed; using non-pretrained weights. "
                f"Error: {type(exc).__name__}: {exc}\n"
            )
        model = constructor(weights=None)
        pretrained_used = False

    model = replace_classifier(model_key, model, num_classes)
    print(f"Model ready: {DISPLAY_NAMES[model_key]} | pretrained_used={pretrained_used}", flush=True)
    return model, pretrained_used


def make_loaders(
    split_df: pd.DataFrame,
    label_to_idx: dict[str, int],
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_transform, eval_transform = get_transforms()
    train_ds = SkinDiseaseDataset(split_df[split_df["split"] == "train"], label_to_idx, train_transform)
    val_ds = SkinDiseaseDataset(split_df[split_df["split"] == "validation"], label_to_idx, eval_transform)
    test_ds = SkinDiseaseDataset(split_df[split_df["split"] == "test"], label_to_idx, eval_transform)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader


def class_weights(split_df: pd.DataFrame, label_to_idx: dict[str, int], device: torch.device) -> torch.Tensor:
    train_labels = split_df.loc[split_df["split"] == "train", "disease_label"]
    counts = train_labels.value_counts()
    weights = []
    total = len(train_labels)
    num_classes = len(label_to_idx)
    for label in DISEASE_LABELS:
        count = counts.get(label, 0)
        if count <= 0:
            raise ValueError(f"No training samples found for class: {label}")
        weights.append(total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for images, labels, _paths in loader:
        images = images.to(device)
        labels = labels.to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        preds = logits.argmax(dim=1)
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        total_count += batch_size

    return total_loss / total_count, total_correct / total_count


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[str], list[int], list[int], np.ndarray]:
    model.eval()
    all_paths: list[str] = []
    all_true: list[int] = []
    all_pred: list[int] = []
    all_probs: list[np.ndarray] = []

    for images, labels, paths in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        all_paths.extend(paths)
        all_true.extend(labels.numpy().tolist())
        all_pred.extend(preds.tolist())
        all_probs.append(probs)

    return all_paths, all_true, all_pred, np.vstack(all_probs)


def save_predictions(
    output_path: Path,
    paths: list[str],
    y_true: list[int],
    y_pred: list[int],
    probs: np.ndarray,
    idx_to_label: dict[int, str],
) -> None:
    rows = []
    for path, true_idx, pred_idx, prob_row in zip(paths, y_true, y_pred, probs):
        row = {
            "image_path": path,
            "true_label": idx_to_label[true_idx],
            "pred_label": idx_to_label[pred_idx],
            "correct_or_wrong": "correct" if true_idx == pred_idx else "wrong",
        }
        for idx, label in idx_to_label.items():
            row[f"prob_{label}"] = float(prob_row[idx])
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_path, index=False)


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    accuracy = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
    }


def is_memory_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "out of memory" in message or "mps backend out of memory" in message or "cuda" in message and "memory" in message


def train_model(
    model_key: str,
    split_df: pd.DataFrame,
    label_to_idx: dict[str, int],
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    epochs: int,
    patience: int,
    num_workers: int,
    freeze_backbone_flag: bool,
) -> TrainResult:
    display_name = DISPLAY_NAMES[model_key]
    safe_name = FILE_STEMS[model_key]
    checkpoint_dir = output_dir / "checkpoints"
    log_dir = output_dir / "training_logs"
    pred_dir = output_dir / "predictions"
    cm_dir = output_dir / "confusion_matrices"
    for d in [checkpoint_dir, log_dir, pred_dir, cm_dir]:
        d.mkdir(parents=True, exist_ok=True)

    run_log_path = log_dir / f"{safe_name}_runtime_log.txt"
    train_loader, val_loader, test_loader = make_loaders(split_df, label_to_idx, batch_size, num_workers)

    try:
        model, pretrained_used = build_model(model_key, len(label_to_idx), run_log_path)
        if freeze_backbone_flag:
            model = freeze_backbone(model_key, model)
            print(f"Backbone frozen for {display_name}; only classifier head will be trained.", flush=True)
        model = model.to(device)
        weights = class_weights(split_df, label_to_idx, device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LEARNING_RATE)
        best_val_loss = float("inf")
        best_epoch = -1
        epochs_without_improvement = 0
        training_rows = []
        best_path = checkpoint_dir / f"{safe_name}_best.pth"

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            train_loss, train_acc = run_one_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_acc = run_one_epoch(model, val_loader, criterion, device, optimizer=None)
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_key": model_key,
                        "display_name": display_name,
                        "architecture_type": ARCHITECTURE_TYPES[model_key],
                        "pretrained_used": pretrained_used,
                        "backbone_frozen": freeze_backbone_flag,
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                        "state_dict": model.state_dict(),
                        "label_order": DISEASE_LABELS,
                    },
                    best_path,
                )
            else:
                epochs_without_improvement += 1

            training_rows.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "best_val_loss": best_val_loss,
                    "is_best_epoch": improved,
                }
            )
            pd.DataFrame(training_rows).to_csv(log_dir / f"{safe_name}_training_log.csv", index=False)

            elapsed_min = (time.time() - epoch_start) / 60
            marker = "best" if improved else f"no_improve={epochs_without_improvement}/{patience}"
            print(
                f"{display_name} epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                f"{marker} | {elapsed_min:.1f} min",
                flush=True,
            )

            if epochs_without_improvement >= patience:
                print(f"Early stopping {display_name} at epoch {epoch}.", flush=True)
                break

        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])

        paths, y_true, y_pred, probs = predict(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred)
        idx_to_label = {idx: label for label, idx in label_to_idx.items()}
        save_predictions(pred_dir / f"{safe_name}_test_predictions.csv", paths, y_true, y_pred, probs, idx_to_label)

        labels_idx = list(range(len(DISEASE_LABELS)))
        cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
        cm_df = pd.DataFrame(cm, index=DISEASE_LABELS, columns=DISEASE_LABELS)
        cm_df.to_csv(cm_dir / f"{safe_name}_confusion_matrix.csv")

        row_sums = cm.sum(axis=1, keepdims=True)
        normalized_cm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        normalized_cm_df = pd.DataFrame(normalized_cm, index=DISEASE_LABELS, columns=DISEASE_LABELS)
        normalized_cm_df.to_csv(cm_dir / f"{safe_name}_normalized_confusion_matrix.csv")

        report = classification_report(
            y_true,
            y_pred,
            labels=labels_idx,
            target_names=DISEASE_LABELS,
            output_dict=True,
            zero_division=0,
        )
        per_class_rows = []
        for label in DISEASE_LABELS:
            per_class_rows.append(
                {
                    "model": display_name,
                    "disease_label": label,
                    "precision": report[label]["precision"],
                    "recall": report[label]["recall"],
                    "f1_score": report[label]["f1-score"],
                    "support": report[label]["support"],
                }
            )
        pd.DataFrame(per_class_rows).to_csv(output_dir / f"_per_class_{safe_name}.csv", index=False)

        return TrainResult(
            model_key=model_key,
            display_name=display_name,
            architecture_type=ARCHITECTURE_TYPES[model_key],
            pretrained_used=pretrained_used,
            best_val_loss=best_val_loss,
            best_epoch=best_epoch,
            **metrics,
        )
    except RuntimeError as exc:
        if batch_size > FALLBACK_BATCH_SIZE and is_memory_error(exc):
            with run_log_path.open("a") as f:
                f.write(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"Memory error at batch_size={batch_size}; retrying with batch_size={FALLBACK_BATCH_SIZE}. "
                    f"Error: {type(exc).__name__}: {exc}\n"
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return train_model(
                model_key=model_key,
                split_df=split_df,
                label_to_idx=label_to_idx,
                output_dir=output_dir,
                device=device,
                batch_size=FALLBACK_BATCH_SIZE,
                epochs=epochs,
                patience=patience,
                num_workers=num_workers,
                freeze_backbone_flag=freeze_backbone_flag,
            )
        raise
    except OSError as exc:
        if exc.errno == errno.EMFILE and num_workers > 0:
            with run_log_path.open("a") as f:
                f.write(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"Too many open files with num_workers={num_workers}; retrying with num_workers=0. "
                    f"Error: {type(exc).__name__}: {exc}\n"
                )
            print(
                f"{display_name}: Too many open files with num_workers={num_workers}; retrying with num_workers=0.",
                flush=True,
            )
            return train_model(
                model_key=model_key,
                split_df=split_df,
                label_to_idx=label_to_idx,
                output_dir=output_dir,
                device=device,
                batch_size=batch_size,
                epochs=epochs,
                patience=patience,
                num_workers=0,
                freeze_backbone_flag=freeze_backbone_flag,
            )
        raise


def validate_split_file(split_df: pd.DataFrame) -> pd.DataFrame:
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

    missing_splits = sorted({"train", "validation", "test"} - set(split_df["split"]))
    if missing_splits:
        raise ValueError(f"Split CSV is missing these splits: {missing_splits}")

    return split_df


def limit_samples_per_class(
    split_df: pd.DataFrame,
    max_train_per_class: int | None,
    max_val_per_class: int | None,
    max_test_per_class: int | None,
) -> pd.DataFrame:
    limits = {
        "train": max_train_per_class,
        "validation": max_val_per_class,
        "test": max_test_per_class,
    }
    sampled_parts = []
    for split_name, split_part in split_df.groupby("split", sort=False):
        limit = limits.get(split_name)
        if limit is None or limit <= 0:
            sampled_parts.append(split_part)
            continue
        for _label, class_part in split_part.groupby("disease_label", sort=False):
            n = min(limit, len(class_part))
            sampled_parts.append(class_part.sample(n=n, random_state=SEED))
    return pd.concat(sampled_parts, ignore_index=True).sort_values(["split", "disease_label", "image_path"])


def select_primary_model(metrics_df: pd.DataFrame) -> pd.Series:
    sorted_df = metrics_df.sort_values(
        by=["macro_f1", "weighted_f1", "accuracy"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return sorted_df.iloc[0]


def write_best_model_summary(best_row: pd.Series, output_path: Path) -> None:
    lines = [
        "Primary model selection summary",
        "===============================",
        "",
        "Selection rule:",
        "1. Highest macro F1",
        "2. If macro F1 is close, compare weighted F1",
        "3. If still close, compare accuracy",
        "",
        f"Primary model: {best_row['model']}",
        f"Architecture type: {best_row['architecture_type']}",
        f"Pretrained used: {best_row['pretrained_used']}",
        f"Accuracy: {best_row['accuracy']:.6f}",
        f"Macro F1: {best_row['macro_f1']:.6f}",
        f"Weighted F1: {best_row['weighted_f1']:.6f}",
        f"Best validation loss: {best_row['best_val_loss']:.6f}",
        f"Best epoch: {int(best_row['best_epoch'])}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1: train and evaluate classification models only.")
    parser.add_argument("--split_csv", type=Path, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_train_per_class", type=int, default=None)
    parser.add_argument("--max_val_per_class", type=int, default=None)
    parser.add_argument("--max_test_per_class", type=int, default=None)
    parser.add_argument("--freeze_backbone", action="store_true")
    return parser.parse_args()


def main() -> None:
    set_seed(SEED)
    args = parse_args()
    split_csv = args.split_csv.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_models = normalize_model_names(args.models)
    split_df = validate_split_file(pd.read_csv(split_csv))
    split_df = limit_samples_per_class(
        split_df,
        max_train_per_class=args.max_train_per_class,
        max_val_per_class=args.max_val_per_class,
        max_test_per_class=args.max_test_per_class,
    )
    label_to_idx = {label: idx for idx, label in enumerate(DISEASE_LABELS)}
    device = get_device()
    effective_num_workers = args.num_workers
    if device.type in {"mps", "cpu"} and args.num_workers > 0:
        print(
            f"num_workers={args.num_workers} can cause 'Too many open files' on macOS/{device.type}; "
            "using num_workers=0 instead.",
            flush=True,
        )
        effective_num_workers = 0
    split_sizes = split_df["split"].value_counts().to_dict()
    print(
        f"Using samples: train={split_sizes.get('train', 0)}, "
        f"validation={split_sizes.get('validation', 0)}, test={split_sizes.get('test', 0)}",
        flush=True,
    )

    with (output_dir / "run_config.json").open("w") as f:
        json.dump(
            {
                "seed": SEED,
                "split_csv": str(split_csv),
                "models": [DISPLAY_NAMES[m] for m in selected_models],
                "label_order": DISEASE_LABELS,
                "device": str(device),
                "input_size": IMAGE_SIZE,
                "batch_size_requested": args.batch_size,
                "fallback_batch_size": FALLBACK_BATCH_SIZE,
                "epochs": args.epochs,
                "patience": args.patience,
                "num_workers_requested": args.num_workers,
                "num_workers_effective": effective_num_workers,
                "max_train_per_class": args.max_train_per_class,
                "max_val_per_class": args.max_val_per_class,
                "max_test_per_class": args.max_test_per_class,
                "freeze_backbone": args.freeze_backbone,
                "optimizer": "AdamW",
                "learning_rate": LEARNING_RATE,
                "loss": "weighted_cross_entropy",
                "figures_generated": False,
            },
            f,
            indent=2,
        )

    all_results: list[TrainResult] = []
    for model_key in selected_models:
        print(f"Training {DISPLAY_NAMES[model_key]} on {device}...", flush=True)
        result = train_model(
            model_key=model_key,
            split_df=split_df,
            label_to_idx=label_to_idx,
            output_dir=output_dir,
            device=device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            num_workers=effective_num_workers,
            freeze_backbone_flag=args.freeze_backbone,
        )
        all_results.append(result)

    metrics_df = pd.DataFrame(
        [
            {
                "model": r.display_name,
                "architecture_type": r.architecture_type,
                "pretrained_used": r.pretrained_used,
                "accuracy": r.accuracy,
                "macro_precision": r.macro_precision,
                "macro_recall": r.macro_recall,
                "macro_f1": r.macro_f1,
                "weighted_precision": r.weighted_precision,
                "weighted_recall": r.weighted_recall,
                "weighted_f1": r.weighted_f1,
                "best_val_loss": r.best_val_loss,
                "best_epoch": r.best_epoch,
            }
            for r in all_results
        ]
    )
    metrics_df.to_csv(output_dir / "model_comparison_metrics.csv", index=False)

    per_class_files = sorted(output_dir.glob("_per_class_*.csv"))
    if per_class_files:
        per_class_df = pd.concat([pd.read_csv(p) for p in per_class_files], ignore_index=True)
        per_class_df.to_csv(output_dir / "per_class_metrics.csv", index=False)
        for p in per_class_files:
            p.unlink()

    best_row = select_primary_model(metrics_df)
    write_best_model_summary(best_row, output_dir / "best_model_summary.txt")
    print("Classification training completed.", flush=True)
    print(f"Outputs saved to: {output_dir}", flush=True)
    print(f"Primary model: {best_row['model']}", flush=True)


if __name__ == "__main__":
    main()
