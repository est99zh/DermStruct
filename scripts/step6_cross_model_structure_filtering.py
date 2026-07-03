from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
DEFAULT_SIMILARITY_DIR = PROJECT_DIR / "results" / "similarity"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "results" / "cross_model_structure"

FORMAL_MODELS = [
    "mobilenet_v3",
    "densenet121",
    "efficientnet_b0",
    "resnet50",
    "mobilenet_v2",
]

MODEL_ALIASES = {
    "mobilenet_v3": "mobilenet_v3",
    "MobileNetV3": "mobilenet_v3",
    "densenet121": "densenet121",
    "DenseNet121": "densenet121",
    "efficientnet_b0": "efficientnet_b0",
    "EfficientNetB0": "efficientnet_b0",
    "resnet50": "resnet50",
    "ResNet50": "resnet50",
    "mobilenet_v2": "mobilenet_v2",
    "MobileNetV2": "mobilenet_v2",
}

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

METRICS = [
    "cosine_similarity",
    "euclidean_inverse_similarity",
    "euclidean_minmax_similarity",
    "confusion_similarity",
]

PRIMARY_EVIDENCE_METRICS = {
    "cosine_similarity": "cosine",
    "euclidean_minmax_similarity": "euclidean_minmax",
    "confusion_similarity": "confusion",
}


def normalize_model_names(raw_names: list[str] | None) -> list[str]:
    if not raw_names:
        return FORMAL_MODELS.copy()
    normalized = []
    for name in raw_names:
        if name not in MODEL_ALIASES:
            valid = ", ".join(FORMAL_MODELS)
            raise ValueError(f"Unsupported model '{name}'. Valid formal CNN models: {valid}")
        model = MODEL_ALIASES[name]
        if model not in normalized:
            normalized.append(model)
    return normalized


def canonical_pair(disease_i: str, disease_j: str) -> str:
    order = {label: idx for idx, label in enumerate(DISEASE_LABELS)}
    a, b = sorted([str(disease_i), str(disease_j)], key=lambda d: order.get(d, 10_000))
    return f"{a} || {b}"


def add_pair_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pair_id"] = [
        canonical_pair(a, b) for a, b in zip(df["disease_i"], df["disease_j"])
    ]
    return df


def load_pairwise_tables(models: list[str], similarity_dir: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    all_path = similarity_dir / "all_models_pairwise_similarity_table.csv"
    if all_path.exists():
        all_df = pd.read_csv(all_path)
    else:
        all_df = pd.DataFrame()

    tables = {}
    for model in models:
        path = similarity_dir / model / f"{model}_pairwise_similarity_table.csv"
        if not path.exists():
            raise FileNotFoundError(f"Pairwise similarity table not found: {path}")
        df = pd.read_csv(path)
        df = add_pair_id(df)
        tables[model] = df
    if all_df.empty:
        all_df = pd.concat(tables.values(), ignore_index=True)
    else:
        all_df = add_pair_id(all_df)
    return tables, all_df


def input_check(models: list[str], tables: dict[str, pd.DataFrame], output_dir: Path) -> tuple[pd.DataFrame, bool, str]:
    rows = []
    error_messages = []
    reference_pairs = None
    required = {
        "model",
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "pair_id",
        *METRICS,
    }

    for model in models:
        try:
            df = tables[model]
            missing = sorted(required - set(df.columns))
            if missing:
                raise ValueError(f"Missing columns: {missing}")
            n_pairs = int(len(df))
            diseases = set(df["disease_i"]).union(set(df["disease_j"]))
            has_nan = bool(df[list(required & set(df.columns))].isna().any().any())
            pair_set = set(df["pair_id"])
            if n_pairs != 105:
                raise ValueError(f"Expected 105 pairs, found {n_pairs}")
            if len(diseases) != 15:
                raise ValueError(f"Expected 15 unique diseases, found {len(diseases)}")
            if has_nan:
                raise ValueError("NaN values found")
            if reference_pairs is None:
                reference_pairs = pair_set
            elif pair_set != reference_pairs:
                raise ValueError("Disease pair set does not match reference model")
            rows.append(
                {
                    "model": model,
                    "n_pairs": n_pairs,
                    "n_unique_diseases": int(len(diseases)),
                    "has_nan": has_nan,
                    "input_success": True,
                    "error_message": "",
                }
            )
        except Exception as exc:
            message = f"{model}: {type(exc).__name__}: {exc}"
            error_messages.append(message)
            rows.append(
                {
                    "model": model,
                    "n_pairs": len(tables[model]) if model in tables else "",
                    "n_unique_diseases": "",
                    "has_nan": "",
                    "input_success": False,
                    "error_message": message,
                }
            )

    check_df = pd.DataFrame(rows)
    check_df.to_csv(output_dir / "cross_model_input_check.csv", index=False)
    return check_df, bool(check_df["input_success"].all()), " | ".join(error_messages)


def ordered_vectors(tables: dict[str, pd.DataFrame], models: list[str], metric: str) -> tuple[list[str], dict[str, np.ndarray]]:
    reference_order = sorted(tables[models[0]]["pair_id"].tolist())
    vectors = {}
    for model in models:
        indexed = tables[model].set_index("pair_id").loc[reference_order]
        vectors[model] = indexed[metric].to_numpy(dtype=float)
    return reference_order, vectors


def compute_correlations(models: list[str], tables: dict[str, pd.DataFrame], output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for metric in METRICS:
        _, vectors = ordered_vectors(tables, models, metric)
        for model_i, model_j in combinations(models, 2):
            x = vectors[model_i]
            y = vectors[model_j]
            pr = pearsonr(x, y)
            sr = spearmanr(x, y)
            rows.append(
                {
                    "metric": metric,
                    "model_i": model_i,
                    "model_j": model_j,
                    "pearson_r": float(pr.statistic),
                    "pearson_p": float(pr.pvalue),
                    "spearman_r": float(sr.statistic),
                    "spearman_p": float(sr.pvalue),
                    "n_pairs": int(len(x)),
                }
            )
    corr_df = pd.DataFrame(rows)
    corr_df.to_csv(output_dir / "cross_model_similarity_correlation.csv", index=False)

    summary_rows = []
    for metric, part in corr_df.groupby("metric", sort=False):
        summary_rows.append(
            {
                "metric": metric,
                "mean_pearson_r": float(part["pearson_r"].mean()),
                "std_pearson_r": float(part["pearson_r"].std(ddof=1)),
                "min_pearson_r": float(part["pearson_r"].min()),
                "max_pearson_r": float(part["pearson_r"].max()),
                "mean_spearman_r": float(part["spearman_r"].mean()),
                "std_spearman_r": float(part["spearman_r"].std(ddof=1)),
                "min_spearman_r": float(part["spearman_r"].min()),
                "max_spearman_r": float(part["spearman_r"].max()),
                "n_model_pairs": int(len(part)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "cross_model_similarity_correlation_summary.csv", index=False)
    return corr_df, summary_df


def topk_sets(tables: dict[str, pd.DataFrame], models: list[str], metric: str, top_k: int) -> dict[str, set[str]]:
    sets = {}
    for model in models:
        top = tables[model].sort_values(metric, ascending=False).head(top_k)
        sets[model] = set(top["pair_id"])
    return sets


def compute_topk_overlap(
    models: list[str],
    tables: dict[str, pd.DataFrame],
    top_k_values: list[int],
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for metric in METRICS:
        for top_k in top_k_values:
            sets = topk_sets(tables, models, metric, top_k)
            for model_i, model_j in combinations(models, 2):
                inter = sets[model_i] & sets[model_j]
                union = sets[model_i] | sets[model_j]
                rows.append(
                    {
                        "metric": metric,
                        "top_k": int(top_k),
                        "model_i": model_i,
                        "model_j": model_j,
                        "n_overlap": int(len(inter)),
                        "n_union": int(len(union)),
                        "jaccard_overlap": float(len(inter) / len(union)) if union else np.nan,
                    }
                )
    overlap_df = pd.DataFrame(rows)
    overlap_df.to_csv(output_dir / "cross_model_topk_overlap.csv", index=False)

    summary_rows = []
    for (metric, top_k), part in overlap_df.groupby(["metric", "top_k"], sort=False):
        summary_rows.append(
            {
                "metric": metric,
                "top_k": int(top_k),
                "mean_jaccard_overlap": float(part["jaccard_overlap"].mean()),
                "std_jaccard_overlap": float(part["jaccard_overlap"].std(ddof=1)),
                "min_jaccard_overlap": float(part["jaccard_overlap"].min()),
                "max_jaccard_overlap": float(part["jaccard_overlap"].max()),
                "n_model_pairs": int(len(part)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "cross_model_topk_overlap_summary.csv", index=False)
    return overlap_df, summary_df


def pair_metadata(tables: dict[str, pd.DataFrame], primary_model: str) -> pd.DataFrame:
    cols = [
        "pair_id",
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
    ]
    return tables[primary_model][cols].drop_duplicates("pair_id").set_index("pair_id")


def stable_pairs_by_metric(
    models: list[str],
    tables: dict[str, pd.DataFrame],
    primary_model: str,
    top_k_values: list[int],
    output_dir: Path,
) -> pd.DataFrame:
    meta = pair_metadata(tables, primary_model)
    all_pair_ids = sorted(meta.index.tolist())
    rows = []

    for metric in METRICS:
        value_matrix = pd.DataFrame(index=all_pair_ids)
        for model in models:
            indexed = tables[model].set_index("pair_id").loc[all_pair_ids]
            value_matrix[model] = indexed[metric].astype(float)
        mean_values = value_matrix.mean(axis=1)
        std_values = value_matrix.std(axis=1, ddof=1)
        min_values = value_matrix.min(axis=1)
        max_values = value_matrix.max(axis=1)
        cv_values = std_values / mean_values.replace(0, np.nan).abs()
        std_threshold = float(std_values.median())

        for top_k in top_k_values:
            top_sets = topk_sets(tables, models, metric, top_k)
            for pair_id in all_pair_ids:
                appearance_count = sum(pair_id in top_sets[model] for model in models)
                stable_by_count = appearance_count >= 4
                stable_by_count_and_low_std = appearance_count >= 3 and std_values.loc[pair_id] <= std_threshold
                record_meta = meta.loc[pair_id]
                rows.append(
                    {
                        "metric": metric,
                        "top_k": int(top_k),
                        "disease_i": record_meta["disease_i"],
                        "disease_j": record_meta["disease_j"],
                        "clinical_group_i": record_meta["clinical_group_i"],
                        "clinical_group_j": record_meta["clinical_group_j"],
                        "same_clinical_group": bool(record_meta["same_clinical_group"]),
                        "appearance_count": int(appearance_count),
                        "appearance_ratio": float(appearance_count / len(models)),
                        "mean_similarity": float(mean_values.loc[pair_id]),
                        "std_similarity": float(std_values.loc[pair_id]),
                        "min_similarity": float(min_values.loc[pair_id]),
                        "max_similarity": float(max_values.loc[pair_id]),
                        "coefficient_of_variation": float(cv_values.loc[pair_id]) if pd.notna(cv_values.loc[pair_id]) else np.nan,
                        "stable_by_count": bool(stable_by_count),
                        "stable_by_count_and_low_std": bool(stable_by_count_and_low_std),
                        "cross_model_stable": bool(stable_by_count or stable_by_count_and_low_std),
                    }
                )

    stable_df = pd.DataFrame(rows)
    stable_df.to_csv(output_dir / "cross_model_stable_pairs_by_metric.csv", index=False)
    return stable_df


def primary_model_pair_filtering(
    models: list[str],
    tables: dict[str, pd.DataFrame],
    primary_model: str,
    stable_df: pd.DataFrame,
    output_dir: Path,
    top_k: int = 20,
) -> pd.DataFrame:
    primary_df = tables[primary_model].copy()
    all_pair_ids = primary_df["pair_id"].tolist()
    result = primary_df.copy()

    for metric, prefix in PRIMARY_EVIDENCE_METRICS.items():
        top_sets = topk_sets(tables, models, metric, top_k)
        appearances = {
            pair_id: sum(pair_id in top_sets[model] for model in models)
            for pair_id in all_pair_ids
        }
        value_matrix = pd.DataFrame(index=all_pair_ids)
        for model in models:
            value_matrix[model] = tables[model].set_index("pair_id").loc[all_pair_ids, metric].astype(float)

        stable_lookup = stable_df[
            (stable_df["metric"] == metric) & (stable_df["top_k"] == top_k)
        ].copy()
        stable_lookup["pair_id"] = [
            canonical_pair(a, b) for a, b in zip(stable_lookup["disease_i"], stable_lookup["disease_j"])
        ]
        stable_map = dict(zip(stable_lookup["pair_id"], stable_lookup["cross_model_stable"]))

        result[f"{prefix}_topk_appearance_count"] = result["pair_id"].map(appearances).astype(int)
        result[f"{prefix}_cross_model_stable"] = result["pair_id"].map(stable_map).fillna(False).astype(bool)
        result[f"mean_{prefix}_across_models"] = result["pair_id"].map(value_matrix.mean(axis=1).to_dict())
        result[f"std_{prefix}_across_models"] = result["pair_id"].map(value_matrix.std(axis=1, ddof=1).to_dict())

    result.to_csv(output_dir / f"{primary_model}_pairs_with_cross_model_evidence.csv", index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter cross-model stable AI-derived disease relationships using pairwise similarity tables."
    )
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--primary_model", default="mobilenet_v3")
    parser.add_argument("--top_k_values", nargs="*", type=int, default=[5, 10, 15, 20])
    parser.add_argument("--similarity_dir", type=Path, default=DEFAULT_SIMILARITY_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = normalize_model_names(args.models)
    primary_model = MODEL_ALIASES.get(args.primary_model, args.primary_model)
    if primary_model not in models:
        raise ValueError(f"Primary model '{primary_model}' must be included in --models.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "models": models,
        "primary_model": primary_model,
        "top_k_values": args.top_k_values,
        "similarity_dir": str(args.similarity_dir),
        "output_dir": str(args.output_dir),
        "note": "This script only writes CSV/JSON data files. It does not generate figures.",
    }
    with (args.output_dir / "cross_model_structure_filtering_config.json").open("w") as f:
        json.dump(config, f, indent=2)

    status = {
        "n_models": len(models),
        "n_diseases": len(DISEASE_LABELS),
        "n_pairs_per_model": 105,
        "metrics_analyzed": ";".join(METRICS),
        "top_k_values": ";".join(str(k) for k in args.top_k_values),
        "input_check_success": False,
        "correlation_success": False,
        "topk_overlap_success": False,
        "stable_pair_filtering_success": False,
        "primary_pair_filtering_success": False,
        "error_message": "",
    }
    error_messages = []

    try:
        tables, _ = load_pairwise_tables(models, args.similarity_dir)
        _, ok, msg = input_check(models, tables, args.output_dir)
        status["input_check_success"] = ok
        if msg:
            error_messages.append(msg)
        if not ok:
            raise ValueError("Input check failed. See cross_model_input_check.csv.")
    except Exception as exc:
        status["error_message"] = f"{type(exc).__name__}: {exc}"
        pd.DataFrame([status]).to_csv(args.output_dir / "cross_model_structure_filtering_summary.csv", index=False)
        print(f"Input failed: {status['error_message']}", flush=True)
        return

    try:
        compute_correlations(models, tables, args.output_dir)
        status["correlation_success"] = True
    except Exception as exc:
        error_messages.append(f"correlation: {type(exc).__name__}: {exc}")

    try:
        compute_topk_overlap(models, tables, args.top_k_values, args.output_dir)
        status["topk_overlap_success"] = True
    except Exception as exc:
        error_messages.append(f"topk_overlap: {type(exc).__name__}: {exc}")

    stable_df = None
    try:
        stable_df = stable_pairs_by_metric(models, tables, primary_model, args.top_k_values, args.output_dir)
        status["stable_pair_filtering_success"] = True
    except Exception as exc:
        error_messages.append(f"stable_pair_filtering: {type(exc).__name__}: {exc}")

    if stable_df is not None:
        try:
            primary_model_pair_filtering(
                models=models,
                tables=tables,
                primary_model=primary_model,
                stable_df=stable_df,
                output_dir=args.output_dir,
                top_k=20,
            )
            status["primary_pair_filtering_success"] = True
        except Exception as exc:
            error_messages.append(f"primary_pair_filtering: {type(exc).__name__}: {exc}")

    status["error_message"] = " | ".join(error_messages)
    pd.DataFrame([status]).to_csv(args.output_dir / "cross_model_structure_filtering_summary.csv", index=False)
    print(f"Saved Step 6 outputs to: {args.output_dir}", flush=True)
    if status["error_message"]:
        print(f"Notes/errors: {status['error_message']}", flush=True)


if __name__ == "__main__":
    main()
