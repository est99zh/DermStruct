from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split


SEED = 42

DEFAULT_DATASET_DIR = Path("/Users/jingxizhang/Desktop/skin disease/archive")
DEFAULT_OUTPUT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")

EXPECTED_CLASSES = [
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

FOLDER_LABEL_ALIASES = {
    "Dermato Fibroma": "Dermatofibroma",
    "Dermatofibroma": "Dermatofibroma",
}

CLINICAL_GROUPS = {
    "Inflammatory": ["Acne", "Dyshidrotic Eczema"],
    "Infectious": ["Chickenpox", "Ringworm", "Nail Fungus"],
    "Benign lesion": [
        "Nevus",
        "Pigmented Benign Keratosis",
        "Seborrheic Keratosis",
        "Dermatofibroma",
        "Vascular Lesion",
    ],
    "Precancerous": ["Actinic Keratosis"],
    "Malignant": ["Basal Cell Carcinoma", "Melanoma", "Squamous Cell Carcinoma"],
    "Normal": ["Normal Skin"],
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
}


def canonical_label(folder_name: str) -> str:
    return FOLDER_LABEL_ALIASES.get(folder_name, folder_name)


def clinical_group_for_label(label: str) -> str:
    for group, labels in CLINICAL_GROUPS.items():
        if label in labels:
            return group
    return "Unknown"


def check_image(path: Path) -> tuple[bool, str, int | None, int | None, str | None]:
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        return False, "non_image_file", None, None, None

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
            image_format = img.format
        return True, "valid_image", width, height, image_format
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"unreadable_or_corrupted: {type(exc).__name__}: {exc}", None, None, None


def discover_class_dirs(dataset_dir: Path) -> list[tuple[str, Path]]:
    """Return (source_split, class_dir) pairs.

    Supports both structures:
    1. dataset_dir / disease_class / images
    2. dataset_dir / train|val|validation|test / disease_class / images
    """
    expected_or_alias = set(EXPECTED_CLASSES) | set(FOLDER_LABEL_ALIASES)
    direct_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())

    direct_class_dirs = [p for p in direct_dirs if canonical_label(p.name) in set(EXPECTED_CLASSES)]
    if direct_class_dirs:
        return [("unspecified", p) for p in direct_class_dirs]

    split_names = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
    }
    pairs: list[tuple[str, Path]] = []
    for split_dir in direct_dirs:
        split_key = split_names.get(split_dir.name.lower())
        if split_key is None:
            continue
        for class_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
            if class_dir.name in expected_or_alias or canonical_label(class_dir.name) in set(EXPECTED_CLASSES):
                pairs.append((split_key, class_dir))
            else:
                pairs.append((split_key, class_dir))
    return pairs


def audit_dataset(dataset_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    invalid_rows: list[dict] = []
    folder_rows: list[dict] = []

    expected_set = set(EXPECTED_CLASSES)
    discovered = discover_class_dirs(dataset_dir)
    class_dirs = [p for _, p in discovered]
    found_raw = {p.name for p in class_dirs}
    found_canonical = {canonical_label(name) for name in found_raw}

    for source_split, class_dir in discovered:
        raw_folder_name = class_dir.name
        disease_label = canonical_label(raw_folder_name)
        folder_status = "expected"
        if raw_folder_name not in expected_set:
            if disease_label in expected_set:
                folder_status = "alias_mapped_to_expected_label"
            else:
                folder_status = "unexpected_folder"

        files = sorted([p for p in class_dir.rglob("*") if p.is_file()])
        valid_count = 0
        invalid_count = 0
        non_image_count = 0

        for file_path in files:
            is_valid, status, width, height, image_format = check_image(file_path)
            if is_valid:
                valid_count += 1
                rows.append(
                    {
                        "image_path": str(file_path),
                        "raw_folder_name": raw_folder_name,
                        "source_split": source_split,
                        "disease_label": disease_label,
                        "clinical_group": clinical_group_for_label(disease_label),
                        "width": width,
                        "height": height,
                        "image_format": image_format,
                    }
                )
            else:
                invalid_count += 1
                if status == "non_image_file":
                    non_image_count += 1
                invalid_rows.append(
                    {
                        "file_path": str(file_path),
                        "raw_folder_name": raw_folder_name,
                        "source_split": source_split,
                        "mapped_disease_label": disease_label,
                        "status": status,
                    }
                )

        folder_rows.append(
            {
                "raw_folder_name": raw_folder_name,
                "source_split": source_split,
                "mapped_disease_label": disease_label,
                "folder_status": folder_status,
                "total_files": len(files),
                "valid_images": valid_count,
                "invalid_or_non_image_files": invalid_count,
                "non_image_files": non_image_count,
            }
        )

    missing_labels = sorted(expected_set - found_canonical)
    for label in missing_labels:
        folder_rows.append(
            {
                "raw_folder_name": "",
                "source_split": "",
                "mapped_disease_label": label,
                "folder_status": "missing_expected_class_folder",
                "total_files": 0,
                "valid_images": 0,
                "invalid_or_non_image_files": 0,
                "non_image_files": 0,
            }
        )

    valid_df = pd.DataFrame(rows)
    invalid_df = pd.DataFrame(invalid_rows)
    folder_audit_df = pd.DataFrame(folder_rows)
    return valid_df, invalid_df, folder_audit_df


def make_clinical_group_mapping() -> pd.DataFrame:
    rows = []
    for group, labels in CLINICAL_GROUPS.items():
        for label in labels:
            rows.append({"disease_label": label, "clinical_group": group})
    return pd.DataFrame(rows).sort_values("disease_label").reset_index(drop=True)


def stratified_split(valid_df: pd.DataFrame) -> pd.DataFrame:
    if valid_df.empty:
        raise ValueError("No valid images found. Cannot create train/validation/test split.")

    labels = valid_df["disease_label"]
    min_count = labels.value_counts().min()
    if min_count < 3:
        raise ValueError(
            "Each class needs at least 3 valid images for stratified train/validation/test split. "
            f"Smallest class has {min_count} valid image(s)."
        )

    train_df, temp_df = train_test_split(
        valid_df,
        test_size=0.30,
        random_state=SEED,
        stratify=valid_df["disease_label"],
        shuffle=True,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["disease_label"],
        shuffle=True,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return split_df[
        [
            "image_path",
            "split",
            "disease_label",
            "clinical_group",
            "raw_folder_name",
            "source_split",
            "width",
            "height",
            "image_format",
        ]
    ].sort_values(["split", "disease_label", "image_path"])


def make_class_counts(valid_df: pd.DataFrame, folder_audit_df: pd.DataFrame) -> pd.DataFrame:
    valid_counts = valid_df.groupby("disease_label").size().rename("valid_images")
    all_labels = pd.Index(EXPECTED_CLASSES, name="disease_label")
    class_counts = valid_counts.reindex(all_labels, fill_value=0).reset_index()
    class_counts["clinical_group"] = class_counts["disease_label"].map(clinical_group_for_label)

    invalid_by_label = folder_audit_df.groupby("mapped_disease_label")["invalid_or_non_image_files"].sum()
    total_by_label = folder_audit_df.groupby("mapped_disease_label")["total_files"].sum()
    class_counts["total_files"] = class_counts["disease_label"].map(total_by_label).fillna(0).astype(int)
    class_counts["invalid_or_non_image_files"] = (
        class_counts["disease_label"].map(invalid_by_label).fillna(0).astype(int)
    )
    return class_counts[["disease_label", "clinical_group", "total_files", "valid_images", "invalid_or_non_image_files"]]


def make_summary_table(
    dataset_dir: Path,
    valid_df: pd.DataFrame,
    invalid_df: pd.DataFrame,
    folder_audit_df: pd.DataFrame,
    split_df: pd.DataFrame,
) -> pd.DataFrame:
    expected_set = set(EXPECTED_CLASSES)
    unexpected = folder_audit_df.loc[folder_audit_df["folder_status"] == "unexpected_folder", "raw_folder_name"].tolist()
    aliases = folder_audit_df.loc[
        folder_audit_df["folder_status"] == "alias_mapped_to_expected_label", "raw_folder_name"
    ].tolist()
    missing = folder_audit_df.loc[
        folder_audit_df["folder_status"] == "missing_expected_class_folder", "mapped_disease_label"
    ].tolist()

    split_counts = split_df["split"].value_counts().to_dict()
    rows = [
        {"item": "dataset_dir", "value": str(dataset_dir)},
        {"item": "random_seed", "value": SEED},
        {"item": "expected_classes", "value": len(expected_set)},
        {"item": "valid_images", "value": len(valid_df)},
        {"item": "invalid_or_non_image_files", "value": len(invalid_df)},
        {"item": "train_images", "value": split_counts.get("train", 0)},
        {"item": "validation_images", "value": split_counts.get("validation", 0)},
        {"item": "test_images", "value": split_counts.get("test", 0)},
        {"item": "unexpected_folders", "value": "; ".join(unexpected) if unexpected else "None"},
        {"item": "alias_mapped_folders", "value": "; ".join(aliases) if aliases else "None"},
        {"item": "missing_expected_class_folders", "value": "; ".join(missing) if missing else "None"},
        {"item": "plot_generation", "value": "Skipped because current project instruction says not to generate figures."},
    ]
    return pd.DataFrame(rows)


def save_outputs(dataset_dir: Path, output_dir: Path) -> None:
    random.seed(SEED)

    data_audit_dir = output_dir / "results" / "data_audit"
    data_audit_dir.mkdir(parents=True, exist_ok=True)

    valid_df, invalid_df, folder_audit_df = audit_dataset(dataset_dir)
    clinical_mapping_df = make_clinical_group_mapping()
    split_df = stratified_split(valid_df)
    class_counts_df = make_class_counts(valid_df, folder_audit_df)
    summary_df = make_summary_table(dataset_dir, valid_df, invalid_df, folder_audit_df, split_df)

    class_counts_df.to_csv(data_audit_dir / "dataset_class_counts.csv", index=False)
    clinical_mapping_df.to_csv(data_audit_dir / "clinical_group_mapping.csv", index=False)
    split_df.to_csv(data_audit_dir / "train_val_test_split.csv", index=False)
    summary_df.to_csv(data_audit_dir / "dataset_summary_table.csv", index=False)

    # Extra audit tables. They are useful for debugging, but they are not figures.
    invalid_df.to_csv(data_audit_dir / "invalid_or_non_image_files.csv", index=False)
    folder_audit_df.to_csv(data_audit_dir / "folder_name_audit.csv", index=False)

    print(f"Dataset audit completed.")
    print(f"Dataset dir: {dataset_dir}")
    print(f"Output dir: {data_audit_dir}")
    print(f"Valid images: {len(valid_df)}")
    print(f"Invalid/non-image files: {len(invalid_df)}")
    print("Figure output skipped by instruction.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 0: dataset audit, label mapping, and stratified split.")
    parser.add_argument("--dataset_dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_dir}")

    save_outputs(dataset_dir=dataset_dir, output_dir=output_dir)


if __name__ == "__main__":
    main()
