from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, linregress, pearsonr, spearmanr


SEED = 42
PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
DEFAULT_SIMILARITY_DIR = PROJECT_DIR / "results" / "similarity"
DEFAULT_CROSS_MODEL_DIR = PROJECT_DIR / "results" / "cross_model_structure"
DEFAULT_CROSS_DATASET_DIR = PROJECT_DIR / "results" / "cross_dataset_structure"
DEFAULT_GROUP_CSV = PROJECT_DIR / "results" / "data_audit" / "clinical_group_mapping.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "results" / "error_association"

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

REQUIRED_COLUMNS = {
    "model",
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

PREDICTORS = [
    "cosine_similarity",
    "euclidean_inverse_similarity",
    "euclidean_minmax_similarity",
]

PREDICTOR_SHORT = {
    "cosine_similarity": "cosine",
    "euclidean_inverse_similarity": "euclidean_inverse",
    "euclidean_minmax_similarity": "euclidean_minmax",
}

OUTCOME = "confusion_similarity"


def normalize_model_names(raw_names: list[str] | None) -> list[str]:
    if not raw_names:
        return FORMAL_MODELS.copy()
    normalized = []
    for name in raw_names:
        if name not in MODEL_ALIASES:
            valid = ", ".join(FORMAL_MODELS)
            raise ValueError(f"Unsupported model '{name}'. Valid models: {valid}")
        model = MODEL_ALIASES[name]
        if model not in normalized:
            normalized.append(model)
    return normalized


def canonical_pair(a: str, b: str) -> str:
    return " || ".join(sorted([str(a), str(b)]))


def add_pair_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pair_id"] = [canonical_pair(a, b) for a, b in zip(df["disease_i"], df["disease_j"])]
    return df


def load_all_similarity(similarity_dir: Path, models: list[str]) -> pd.DataFrame:
    all_path = similarity_dir / "all_models_pairwise_similarity_table.csv"
    if all_path.exists():
        df = pd.read_csv(all_path)
    else:
        frames = []
        for model in models:
            path = similarity_dir / model / f"{model}_pairwise_similarity_table.csv"
            if not path.exists():
                raise FileNotFoundError(f"Pairwise table not found: {path}")
            frames.append(pd.read_csv(path))
        df = pd.concat(frames, ignore_index=True)
    return add_pair_id(df)


def input_check(df: pd.DataFrame, models: list[str], output_dir: Path) -> tuple[pd.DataFrame, bool, str]:
    rows = []
    errors = []
    has_required = REQUIRED_COLUMNS.issubset(df.columns)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    for model in models:
        part = df[df["model"] == model].copy() if "model" in df.columns else pd.DataFrame()
        try:
            if not has_required:
                raise ValueError(f"Missing required columns: {missing}")
            n_pairs = int(len(part))
            if n_pairs != 105:
                raise ValueError(f"Expected 105 pairs, found {n_pairs}")
            has_nan = bool(part[list(REQUIRED_COLUMNS)].isna().any().any())
            if has_nan:
                raise ValueError("NaN values found")
            rows.append(
                {
                    "model": model,
                    "n_pairs": n_pairs,
                    "has_required_columns": True,
                    "has_nan": False,
                    "input_success": True,
                    "error_message": "",
                }
            )
        except Exception as exc:
            msg = f"{model}: {type(exc).__name__}: {exc}"
            errors.append(msg)
            rows.append(
                {
                    "model": model,
                    "n_pairs": int(len(part)),
                    "has_required_columns": bool(has_required),
                    "has_nan": bool(part.isna().any().any()) if not part.empty else "",
                    "input_success": False,
                    "error_message": msg,
                }
            )
    check_df = pd.DataFrame(rows)
    check_df.to_csv(output_dir / "error_association_input_check.csv", index=False)
    return check_df, bool(check_df["input_success"].all()), " | ".join(errors)


def bootstrap_pearson_ci(x: np.ndarray, y: np.ndarray, n_bootstrap: int, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    values = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        bx, by = x[idx], y[idx]
        if np.std(bx) == 0 or np.std(by) == 0:
            continue
        values.append(pearsonr(bx, by).statistic)
    if not values:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def association_for_part(
    part: pd.DataFrame,
    model: str,
    bootstrap_n: int | None = None,
) -> list[dict]:
    rows = []
    y = part[OUTCOME].to_numpy(dtype=float)
    for predictor in PREDICTORS:
        x = part[predictor].to_numpy(dtype=float)
        pr = pearsonr(x, y)
        sr = spearmanr(x, y)
        kt = kendalltau(x, y)
        lr = linregress(x, y)
        ci_lower, ci_upper = (np.nan, np.nan)
        if bootstrap_n is not None and bootstrap_n > 0:
            ci_lower, ci_upper = bootstrap_pearson_ci(x, y, bootstrap_n)
        rows.append(
            {
                "model": model,
                "predictor_metric": predictor,
                "outcome_metric": OUTCOME,
                "n_pairs": int(len(part)),
                "pearson_r": float(pr.statistic),
                "pearson_p": float(pr.pvalue),
                "pearson_bootstrap_ci_lower": ci_lower,
                "pearson_bootstrap_ci_upper": ci_upper,
                "spearman_r": float(sr.statistic),
                "spearman_p": float(sr.pvalue),
                "kendall_tau": float(kt.statistic),
                "kendall_p": float(kt.pvalue),
                "linear_slope": float(lr.slope),
                "linear_intercept": float(lr.intercept),
                "linear_r_value": float(lr.rvalue),
                "linear_r_squared": float(lr.rvalue**2),
                "linear_p": float(lr.pvalue),
                "linear_std_error": float(lr.stderr),
            }
        )
    return rows


def primary_and_all_correlations(
    df: pd.DataFrame,
    models: list[str],
    primary_model: str,
    output_dir: Path,
    bootstrap_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary_part = df[df["model"] == primary_model].copy()
    primary_rows = association_for_part(primary_part, primary_model, bootstrap_n)
    primary_df = pd.DataFrame(primary_rows)
    primary_df.to_csv(output_dir / "primary_model_similarity_confusion_correlation.csv", index=False)

    all_rows = []
    for model in models:
        all_rows.extend(association_for_part(df[df["model"] == model].copy(), model, None))
    all_df = pd.DataFrame(all_rows)
    all_df = all_df.drop(columns=["pearson_bootstrap_ci_lower", "pearson_bootstrap_ci_upper"], errors="ignore")
    all_df.to_csv(output_dir / "all_models_similarity_confusion_correlation.csv", index=False)

    summary_rows = []
    for predictor, part in all_df.groupby("predictor_metric", sort=False):
        summary_rows.append(
            {
                "predictor_metric": predictor,
                "outcome_metric": OUTCOME,
                "n_models": int(part["model"].nunique()),
                "mean_pearson_r": float(part["pearson_r"].mean()),
                "std_pearson_r": float(part["pearson_r"].std(ddof=1)),
                "min_pearson_r": float(part["pearson_r"].min()),
                "max_pearson_r": float(part["pearson_r"].max()),
                "mean_spearman_r": float(part["spearman_r"].mean()),
                "std_spearman_r": float(part["spearman_r"].std(ddof=1)),
                "min_spearman_r": float(part["spearman_r"].min()),
                "max_spearman_r": float(part["spearman_r"].max()),
                "mean_linear_r_squared": float(part["linear_r_squared"].mean()),
                "std_linear_r_squared": float(part["linear_r_squared"].std(ddof=1)),
                "n_significant_pearson_p_lt_0_05": int((part["pearson_p"] < 0.05).sum()),
                "n_significant_spearman_p_lt_0_05": int((part["spearman_p"] < 0.05).sum()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "error_association_cross_model_summary.csv", index=False)
    return primary_df, all_df, summary_df


def primary_pair_table(primary_df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    pair_table = primary_df.copy()
    pair_table["cosine_rank_desc"] = pair_table["cosine_similarity"].rank(ascending=False, method="min").astype(int)
    pair_table["euclidean_inverse_rank_desc"] = pair_table["euclidean_inverse_similarity"].rank(ascending=False, method="min").astype(int)
    pair_table["euclidean_minmax_rank_desc"] = pair_table["euclidean_minmax_similarity"].rank(ascending=False, method="min").astype(int)
    pair_table["confusion_rank_desc"] = pair_table["confusion_similarity"].rank(ascending=False, method="min").astype(int)

    y = pair_table[OUTCOME].to_numpy(dtype=float)
    for predictor in PREDICTORS:
        x = pair_table[predictor].to_numpy(dtype=float)
        lr = linregress(x, y)
        short = PREDICTOR_SHORT[predictor]
        predicted = lr.intercept + lr.slope * x
        pair_table[f"predicted_confusion_by_{short}"] = predicted
        pair_table[f"residual_confusion_by_{short}"] = y - predicted

    pair_table.to_csv(output_dir / "mobilenet_v3_similarity_confusion_pair_table.csv", index=False)
    return pair_table


def top_confused_pairs(pair_table: pd.DataFrame, output_dir: Path, top_n: int) -> pd.DataFrame:
    cols = [
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "confusion_similarity",
        "cosine_similarity",
        "euclidean_distance",
        "euclidean_inverse_similarity",
        "euclidean_minmax_similarity",
        "cosine_rank_desc",
        "euclidean_inverse_rank_desc",
        "euclidean_minmax_rank_desc",
    ]
    top = pair_table.sort_values("confusion_similarity", ascending=False).head(top_n).reset_index(drop=True)
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    top[["rank", *cols]].to_csv(output_dir / "top_confused_pairs_mobilenet_v3.csv", index=False)
    return top


def error_related_pairs(pair_table: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    result = pair_table.copy()
    result["high_confusion"] = result["confusion_rank_desc"] <= 20
    result["high_cosine_similarity"] = result["cosine_rank_desc"] <= 20
    result["high_euclidean_inverse_similarity"] = result["euclidean_inverse_rank_desc"] <= 20
    result["high_euclidean_minmax_similarity"] = result["euclidean_minmax_rank_desc"] <= 20
    result["error_related_similarity_pair"] = result["high_confusion"] & (
        result["high_cosine_similarity"]
        | result["high_euclidean_inverse_similarity"]
        | result["high_euclidean_minmax_similarity"]
    )
    cols = [
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "confusion_similarity",
        "cosine_similarity",
        "euclidean_inverse_similarity",
        "euclidean_minmax_similarity",
        "high_confusion",
        "high_cosine_similarity",
        "high_euclidean_inverse_similarity",
        "high_euclidean_minmax_similarity",
        "error_related_similarity_pair",
    ]
    result[cols].to_csv(output_dir / "error_related_similarity_pairs_mobilenet_v3.csv", index=False)
    return result


def aggregate_cross_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=[
            "pair_id",
            "reproduced_in_any_external_dataset",
            "reproduced_in_all_available_external_datasets",
            "n_external_datasets_reproduced",
        ])
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=[
            "pair_id",
            "reproduced_in_any_external_dataset",
            "reproduced_in_all_available_external_datasets",
            "n_external_datasets_reproduced",
        ])
    df = add_pair_id(df)
    rows = []
    for pair_id, part in df.groupby("pair_id", sort=False):
        rows.append(
            {
                "pair_id": pair_id,
                "reproduced_in_any_external_dataset": bool(part["reproduced_in_any_external_dataset"].fillna(False).astype(bool).any()),
                "reproduced_in_all_available_external_datasets": bool(part["reproduced_in_all_available_external_datasets"].fillna(False).astype(bool).any()),
                "n_external_datasets_reproduced": int(part["n_external_datasets_reproduced"].fillna(0).max()),
            }
        )
    return pd.DataFrame(rows)


def integrate_evidence(
    error_df: pd.DataFrame,
    cross_model_dir: Path,
    cross_dataset_dir: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    integrated = error_df.copy()
    integrated["pair_id"] = [canonical_pair(a, b) for a, b in zip(integrated["disease_i"], integrated["disease_j"])]

    cm_path = cross_model_dir / "mobilenet_v3_pairs_with_cross_model_evidence.csv"
    if cm_path.exists():
        cm = add_pair_id(pd.read_csv(cm_path))
        keep = [
            "pair_id",
            "cosine_cross_model_stable",
            "euclidean_minmax_cross_model_stable",
            "confusion_cross_model_stable",
            "mean_cosine_across_models",
            "std_cosine_across_models",
            "mean_euclidean_minmax_across_models",
            "std_euclidean_minmax_across_models",
            "mean_confusion_across_models",
            "std_confusion_across_models",
        ]
        integrated = integrated.merge(cm[[c for c in keep if c in cm.columns]], on="pair_id", how="left")
    else:
        for col in [
            "cosine_cross_model_stable",
            "euclidean_minmax_cross_model_stable",
            "confusion_cross_model_stable",
            "mean_cosine_across_models",
            "std_cosine_across_models",
            "mean_euclidean_minmax_across_models",
            "std_euclidean_minmax_across_models",
            "mean_confusion_across_models",
            "std_confusion_across_models",
        ]:
            integrated[col] = False if col.endswith("_stable") else np.nan

    cd = aggregate_cross_dataset(cross_dataset_dir / "cross_dataset_reproducible_pairs_summary.csv")
    integrated = integrated.merge(cd, on="pair_id", how="left")

    bool_cols = [
        "cosine_cross_model_stable",
        "euclidean_minmax_cross_model_stable",
        "confusion_cross_model_stable",
        "reproduced_in_any_external_dataset",
        "reproduced_in_all_available_external_datasets",
    ]
    for col in bool_cols:
        if col not in integrated.columns:
            integrated[col] = False
        integrated[col] = integrated[col].fillna(False).astype(bool)
    if "n_external_datasets_reproduced" not in integrated.columns:
        integrated["n_external_datasets_reproduced"] = 0
    integrated["n_external_datasets_reproduced"] = integrated["n_external_datasets_reproduced"].fillna(0).astype(int)

    evidence_cols = [
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "cosine_similarity",
        "euclidean_inverse_similarity",
        "euclidean_minmax_similarity",
        "confusion_similarity",
        "error_related_similarity_pair",
        "cosine_cross_model_stable",
        "euclidean_minmax_cross_model_stable",
        "confusion_cross_model_stable",
        "reproduced_in_any_external_dataset",
        "reproduced_in_all_available_external_datasets",
        "n_external_datasets_reproduced",
    ]
    integrated[evidence_cols].to_csv(
        output_dir / "mobilenet_v3_pairs_with_error_and_validation_evidence.csv",
        index=False,
    )

    score_terms = [
        "error_related_similarity_pair",
        "cosine_cross_model_stable",
        "euclidean_minmax_cross_model_stable",
        "reproduced_in_any_external_dataset",
        "same_clinical_group",
    ]
    categories = integrated.copy()
    categories["evidence_score"] = categories[score_terms].astype(bool).sum(axis=1)
    categories["evidence_category"] = np.select(
        [categories["evidence_score"] >= 3, categories["evidence_score"] == 2],
        ["Strong evidence pair", "Moderate evidence pair"],
        default="Weak evidence pair",
    )
    category_cols = [
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "confusion_similarity",
        "cosine_similarity",
        "euclidean_minmax_similarity",
        "error_related_similarity_pair",
        "cosine_cross_model_stable",
        "euclidean_minmax_cross_model_stable",
        "reproduced_in_any_external_dataset",
        "evidence_score",
        "evidence_category",
    ]
    categories[category_cols].to_csv(output_dir / "disease_pair_evidence_categories.csv", index=False)
    return integrated, categories


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze whether embedding disease similarity explains diagnostic confusion.")
    parser.add_argument("--primary_model", default="mobilenet_v3")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--top_n", type=int, default=30)
    parser.add_argument("--bootstrap_n", type=int, default=1000)
    parser.add_argument("--similarity_dir", type=Path, default=DEFAULT_SIMILARITY_DIR)
    parser.add_argument("--cross_model_dir", type=Path, default=DEFAULT_CROSS_MODEL_DIR)
    parser.add_argument("--cross_dataset_dir", type=Path, default=DEFAULT_CROSS_DATASET_DIR)
    parser.add_argument("--clinical_group_csv", type=Path, default=DEFAULT_GROUP_CSV)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = normalize_model_names(args.models)
    primary_model = MODEL_ALIASES.get(args.primary_model, args.primary_model)
    if primary_model not in models:
        raise ValueError(f"Primary model '{primary_model}' must be included in --models.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "diagnostic_error_association_config.json").open("w") as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=2)

    status = {
        "primary_model": primary_model,
        "n_models_analyzed": len(models),
        "n_pairs_primary_model": "",
        "n_pairs_all_models": "",
        "predictors_analyzed": ";".join(PREDICTORS),
        "outcome_metric": OUTCOME,
        "primary_best_predictor_by_pearson": "",
        "primary_best_predictor_pearson_r": "",
        "primary_best_predictor_spearman_r": "",
        "primary_best_predictor_r_squared": "",
        "n_error_related_similarity_pairs": "",
        "n_strong_evidence_pairs": "",
        "n_moderate_evidence_pairs": "",
        "input_check_success": False,
        "primary_correlation_success": False,
        "all_model_correlation_success": False,
        "pair_table_success": False,
        "evidence_integration_success": False,
        "error_message": "",
    }
    errors = []

    try:
        all_df = load_all_similarity(args.similarity_dir, models)
        check_df, ok, msg = input_check(all_df, models, args.output_dir)
        status["input_check_success"] = ok
        if msg:
            errors.append(msg)
        if not ok:
            raise ValueError("Input check failed. See error_association_input_check.csv.")

        primary_raw = all_df[all_df["model"] == primary_model].copy()
        status["n_pairs_primary_model"] = int(len(primary_raw))
        status["n_pairs_all_models"] = int(len(all_df[all_df["model"].isin(models)]))

        primary_corr, all_corr, _ = primary_and_all_correlations(
            all_df[all_df["model"].isin(models)].copy(),
            models,
            primary_model,
            args.output_dir,
            args.bootstrap_n,
        )
        status["primary_correlation_success"] = True
        status["all_model_correlation_success"] = True

        best = primary_corr.sort_values("pearson_r", ascending=False).iloc[0]
        status["primary_best_predictor_by_pearson"] = best["predictor_metric"]
        status["primary_best_predictor_pearson_r"] = float(best["pearson_r"])
        status["primary_best_predictor_spearman_r"] = float(best["spearman_r"])
        status["primary_best_predictor_r_squared"] = float(best["linear_r_squared"])

        pair_df = primary_pair_table(primary_raw, args.output_dir)
        top_confused_pairs(pair_df, args.output_dir, args.top_n)
        error_df = error_related_pairs(pair_df, args.output_dir)
        status["pair_table_success"] = True
        status["n_error_related_similarity_pairs"] = int(error_df["error_related_similarity_pair"].sum())

        _, categories = integrate_evidence(error_df, args.cross_model_dir, args.cross_dataset_dir, args.output_dir)
        status["evidence_integration_success"] = True
        status["n_strong_evidence_pairs"] = int((categories["evidence_category"] == "Strong evidence pair").sum())
        status["n_moderate_evidence_pairs"] = int((categories["evidence_category"] == "Moderate evidence pair").sum())
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

    status["error_message"] = " | ".join(errors)
    pd.DataFrame([status]).to_csv(args.output_dir / "diagnostic_error_association_summary.csv", index=False)
    print(f"Saved Step 8 outputs to: {args.output_dir}", flush=True)
    if status["error_message"]:
        print(f"Notes/errors: {status['error_message']}", flush=True)


if __name__ == "__main__":
    main()
