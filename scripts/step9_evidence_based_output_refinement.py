from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
DEFAULT_RESULTS_DIR = PROJECT_DIR / "results"
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "final_refinement"

PRIMARY_MODEL = "mobilenet_v3"
EMBEDDING_METRICS = [
    "cosine_similarity",
    "euclidean_inverse_similarity",
    "euclidean_minmax_similarity",
]


def canonical_pair(a: str, b: str) -> str:
    return " || ".join(sorted([str(a), str(b)]))


def add_pair_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pair_id"] = [canonical_pair(a, b) for a, b in zip(df["disease_i"], df["disease_j"])]
    return df


def minmax(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").fillna(0.0)
    lo = float(series.min())
    hi = float(series.max())
    if np.isclose(lo, hi):
        return pd.Series(np.ones(len(series)), index=series.index) if hi > 0 else pd.Series(np.zeros(len(series)), index=series.index)
    return (series - lo) / (hi - lo)


def input_files(results_dir: Path, primary_model: str) -> list[tuple[str, Path, bool]]:
    return [
        ("clinical_consistency_metrics", results_dir / "primary_structure" / primary_model / "clinical_consistency_metrics.csv", True),
        ("within_between_similarity_summary", results_dir / "primary_structure" / primary_model / "within_between_similarity_summary.csv", True),
        ("top_disease_pairs_by_metric", results_dir / "primary_structure" / primary_model / "top_disease_pairs_by_metric.csv", True),
        ("candidate_network_edges", results_dir / "primary_structure" / primary_model / "candidate_network_edges.csv", True),
        ("cross_model_similarity_correlation_summary", results_dir / "cross_model_structure" / "cross_model_similarity_correlation_summary.csv", True),
        ("cross_model_topk_overlap_summary", results_dir / "cross_model_structure" / "cross_model_topk_overlap_summary.csv", True),
        ("cross_model_stable_pairs_by_metric", results_dir / "cross_model_structure" / "cross_model_stable_pairs_by_metric.csv", True),
        ("mobilenet_v3_pairs_with_cross_model_evidence", results_dir / "cross_model_structure" / f"{primary_model}_pairs_with_cross_model_evidence.csv", True),
        ("cross_dataset_reproducible_pairs_summary", results_dir / "cross_dataset_structure" / "cross_dataset_reproducible_pairs_summary.csv", False),
        ("cross_dataset_structure_filtering_summary", results_dir / "cross_dataset_structure" / "cross_dataset_structure_filtering_summary.csv", False),
        ("diagnostic_error_association_summary", results_dir / "error_association" / "diagnostic_error_association_summary.csv", True),
        ("primary_model_similarity_confusion_correlation", results_dir / "error_association" / "primary_model_similarity_confusion_correlation.csv", True),
        ("error_association_cross_model_summary", results_dir / "error_association" / "error_association_cross_model_summary.csv", True),
        ("top_confused_pairs_mobilenet_v3", results_dir / "error_association" / "top_confused_pairs_mobilenet_v3.csv", True),
        ("error_related_similarity_pairs_mobilenet_v3", results_dir / "error_association" / "error_related_similarity_pairs_mobilenet_v3.csv", True),
        ("mobilenet_v3_pairs_with_error_and_validation_evidence", results_dir / "error_association" / f"{primary_model}_pairs_with_error_and_validation_evidence.csv", True),
        ("disease_pair_evidence_categories", results_dir / "error_association" / "disease_pair_evidence_categories.csv", True),
    ]


def run_input_check(files: list[tuple[str, Path, bool]], output_dir: Path) -> tuple[pd.DataFrame, bool, str]:
    rows = []
    messages = []
    for name, path, required in files:
        exists = path.exists()
        n_rows = ""
        success = True
        message = ""
        if exists:
            try:
                n_rows = int(len(pd.read_csv(path)))
            except Exception as exc:
                success = False
                message = f"{type(exc).__name__}: {exc}"
        elif required:
            success = False
            message = "required input file missing"
        if message:
            messages.append(f"{name}: {message}")
        rows.append(
            {
                "input_file": str(path),
                "exists": bool(exists),
                "n_rows": n_rows,
                "required_for_step9": bool(required),
                "input_success": bool(success),
                "error_message": message,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "final_refinement_input_check.csv", index=False)
    return df, bool(df.loc[df["required_for_step9"], "input_success"].all()), " | ".join(messages)


def metric_evidence_scores(results_dir: Path, primary_model: str, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    within_between = pd.read_csv(results_dir / "primary_structure" / primary_model / "within_between_similarity_summary.csv")
    cross_model = pd.read_csv(results_dir / "cross_model_structure" / "cross_model_similarity_correlation_summary.csv")
    primary_corr = pd.read_csv(results_dir / "error_association" / "primary_model_similarity_confusion_correlation.csv")

    cd_path = results_dir / "cross_dataset_structure" / "cross_dataset_reproducible_pairs_summary.csv"
    cross_dataset = pd.read_csv(cd_path) if cd_path.exists() else pd.DataFrame()

    rows = []
    for metric in EMBEDDING_METRICS:
        wb = within_between[within_between["similarity_metric"] == metric]
        within_mean = wb.loc[wb["group_type"] == "within_clinical_group", "mean"]
        between_mean = wb.loc[wb["group_type"] == "between_clinical_group", "mean"]
        clinical_raw = float(within_mean.iloc[0] - between_mean.iloc[0]) if len(within_mean) and len(between_mean) else 0.0

        cm = cross_model[cross_model["metric"] == metric]
        cross_model_raw = float(cm["mean_pearson_r"].iloc[0]) if len(cm) and "mean_pearson_r" in cm.columns else 0.0

        if not cross_dataset.empty and "metric" in cross_dataset.columns:
            cd = cross_dataset[cross_dataset["metric"] == metric]
            if len(cross_dataset):
                denom = max(cross_dataset.groupby("metric").size().max(), 1)
                cross_dataset_raw = float(len(cd[cd.get("reproduced_in_any_external_dataset", True).astype(bool)]) / denom)
            else:
                cross_dataset_raw = 0.0
        else:
            cross_dataset_raw = 0.0

        pc = primary_corr[primary_corr["predictor_metric"] == metric]
        error_raw = float(pc["pearson_r"].iloc[0]) if len(pc) else 0.0
        error_raw = max(error_raw, 0.0)

        rows.append(
            {
                "metric": metric,
                "clinical_component_raw": clinical_raw,
                "cross_model_component_raw": cross_model_raw,
                "cross_dataset_component_raw": cross_dataset_raw,
                "error_association_component_raw": error_raw,
            }
        )

    scores = pd.DataFrame(rows)
    for col in [
        "clinical_component",
        "cross_model_component",
        "cross_dataset_component",
        "error_association_component",
    ]:
        scores[f"{col}_norm"] = minmax(scores[f"{col}_raw"])
    scores["final_metric_evidence_score"] = (
        0.25 * scores["clinical_component_norm"]
        + 0.25 * scores["cross_model_component_norm"]
        + 0.25 * scores["cross_dataset_component_norm"]
        + 0.25 * scores["error_association_component_norm"]
    )
    scores["metric_rank"] = scores["final_metric_evidence_score"].rank(ascending=False, method="min").astype(int)
    scores = scores.sort_values(["metric_rank", "metric"]).reset_index(drop=True)
    scores.to_csv(output_dir / "metric_evidence_scores.csv", index=False)

    total = float(scores["final_metric_evidence_score"].sum())
    weights = scores[["metric", "final_metric_evidence_score"]].copy()
    if np.isclose(total, 0):
        weights["refined_weight"] = 1.0 / len(weights)
    else:
        weights["refined_weight"] = weights["final_metric_evidence_score"] / total
    weights.to_csv(output_dir / "refined_metric_weights.csv", index=False)
    return scores, weights


def disease_pair_scores(results_dir: Path, primary_model: str, weights: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    evidence = add_pair_id(pd.read_csv(results_dir / "error_association" / f"{primary_model}_pairs_with_error_and_validation_evidence.csv"))
    categories = add_pair_id(pd.read_csv(results_dir / "error_association" / "disease_pair_evidence_categories.csv"))

    keep_from_cat = ["pair_id", "evidence_category", "evidence_score"]
    evidence = evidence.merge(categories[[c for c in keep_from_cat if c in categories.columns]], on="pair_id", how="left")

    for col in [
        "error_related_similarity_pair",
        "cosine_cross_model_stable",
        "euclidean_minmax_cross_model_stable",
        "confusion_cross_model_stable",
        "reproduced_in_any_external_dataset",
        "reproduced_in_all_available_external_datasets",
        "same_clinical_group",
    ]:
        if col not in evidence.columns:
            evidence[col] = False
        evidence[col] = evidence[col].fillna(False).astype(bool)
    if "n_external_datasets_reproduced" not in evidence.columns:
        evidence["n_external_datasets_reproduced"] = 0
    evidence["n_external_datasets_reproduced"] = evidence["n_external_datasets_reproduced"].fillna(0).astype(int)

    inv_norm = minmax(evidence["euclidean_inverse_similarity"])
    weight_map = dict(zip(weights["metric"], weights["refined_weight"]))
    evidence["embedding_similarity_component"] = (
        weight_map.get("cosine_similarity", 0) * evidence["cosine_similarity"].astype(float)
        + weight_map.get("euclidean_inverse_similarity", 0) * inv_norm
        + weight_map.get("euclidean_minmax_similarity", 0) * evidence["euclidean_minmax_similarity"].astype(float)
    )
    evidence["error_component"] = minmax(evidence["confusion_similarity"])
    evidence["cross_model_component"] = (
        evidence[["cosine_cross_model_stable", "euclidean_minmax_cross_model_stable", "confusion_cross_model_stable"]]
        .astype(bool)
        .sum(axis=1)
        / 3.0
    )
    evidence["cross_dataset_component"] = np.select(
        [
            ~evidence["reproduced_in_any_external_dataset"],
            evidence["n_external_datasets_reproduced"] == 1,
            evidence["n_external_datasets_reproduced"] >= 2,
        ],
        [0.0, 0.5, 1.0],
        default=0.0,
    )
    evidence["clinical_component"] = evidence["same_clinical_group"].astype(float)
    evidence["final_pair_evidence_score"] = (
        0.30 * evidence["embedding_similarity_component"]
        + 0.25 * evidence["error_component"]
        + 0.20 * evidence["cross_model_component"]
        + 0.15 * evidence["cross_dataset_component"]
        + 0.10 * evidence["clinical_component"]
    )
    evidence["final_rank"] = evidence["final_pair_evidence_score"].rank(ascending=False, method="first").astype(int)
    evidence = evidence.sort_values("final_rank").reset_index(drop=True)

    score_cols = [
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "cosine_similarity",
        "euclidean_inverse_similarity",
        "euclidean_minmax_similarity",
        "confusion_similarity",
        "embedding_similarity_component",
        "error_component",
        "cross_model_component",
        "cross_dataset_component",
        "clinical_component",
        "final_pair_evidence_score",
        "final_rank",
    ]
    evidence[score_cols].to_csv(output_dir / "final_disease_pair_evidence_scores.csv", index=False)

    evidence["high_confidence_pair"] = (evidence["final_rank"] <= 20) | (evidence["evidence_category"] == "Strong evidence pair")
    core_conditions = (
        evidence[["error_related_similarity_pair"]].astype(bool).sum(axis=1)
        + (evidence["cross_model_component"] >= 0.67).astype(int)
        + (evidence["cross_dataset_component"] > 0).astype(int)
        + evidence["same_clinical_group"].astype(int)
    )
    evidence["core_high_confidence_pair"] = (evidence["final_rank"] <= 10) & (core_conditions >= 2)

    high_cols = [
        "final_rank",
        "disease_i",
        "disease_j",
        "clinical_group_i",
        "clinical_group_j",
        "same_clinical_group",
        "final_pair_evidence_score",
        "embedding_similarity_component",
        "error_component",
        "cross_model_component",
        "cross_dataset_component",
        "clinical_component",
        "error_related_similarity_pair",
        "evidence_category",
        "high_confidence_pair",
        "core_high_confidence_pair",
    ]
    high = evidence[evidence["high_confidence_pair"]].copy()
    high[high_cols].to_csv(output_dir / "high_confidence_disease_pairs.csv", index=False)

    edges = high.copy()
    edges["edge_type"] = np.select(
        [
            edges["same_clinical_group"] & edges["error_related_similarity_pair"],
            ~edges["same_clinical_group"] & edges["error_related_similarity_pair"],
            edges["same_clinical_group"] & ~edges["error_related_similarity_pair"],
        ],
        ["clinical_and_error_related", "error_related_cross_group", "clinical_same_group"],
        default="structure_supported_only",
    )
    edges_out = pd.DataFrame(
        {
            "source_disease": edges["disease_i"],
            "target_disease": edges["disease_j"],
            "source_clinical_group": edges["clinical_group_i"],
            "target_clinical_group": edges["clinical_group_j"],
            "same_clinical_group": edges["same_clinical_group"],
            "edge_weight": edges["final_pair_evidence_score"],
            "final_pair_evidence_score": edges["final_pair_evidence_score"],
            "edge_type": edges["edge_type"],
            "error_related_similarity_pair": edges["error_related_similarity_pair"],
            "cross_model_supported": edges["cross_model_component"] > 0,
            "cross_dataset_supported": edges["cross_dataset_component"] > 0,
            "clinical_group_supported": edges["same_clinical_group"],
        }
    )
    edges_out.to_csv(output_dir / "refined_network_edges.csv", index=False)
    return evidence, high, edges_out


def write_method_ready_tables(output_dir: Path, metric_scores: pd.DataFrame, weights: pd.DataFrame, pair_scores: pd.DataFrame, summary: dict) -> None:
    ranking = metric_scores.merge(weights[["metric", "refined_weight"]], on="metric", how="left")
    ranking[
        [
            "metric",
            "clinical_component_raw",
            "cross_model_component_raw",
            "cross_dataset_component_raw",
            "error_association_component_raw",
            "refined_weight",
            "metric_rank",
        ]
    ].to_csv(output_dir / "table_metric_ranking_for_methods.csv", index=False)

    pair_scores.head(20)[
        [
            "final_rank",
            "disease_i",
            "disease_j",
            "clinical_group_i",
            "clinical_group_j",
            "final_pair_evidence_score",
            "confusion_similarity",
            "cosine_similarity",
            "euclidean_minmax_similarity",
            "error_related_similarity_pair",
            "evidence_category",
        ]
    ].to_csv(output_dir / "table_top_pairs_for_results.csv", index=False)

    rows = [
        {"statistic_name": key, "statistic_value": value, "note": "Generated by Step 9 evidence-based output refinement"}
        for key, value in summary.items()
    ]
    pd.DataFrame(rows).to_csv(output_dir / "table_summary_statistics_for_results.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evidence-based final output refinement without visualization.")
    parser.add_argument("--primary_model", default=PRIMARY_MODEL)
    parser.add_argument("--results_dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.primary_model != PRIMARY_MODEL:
        raise ValueError("Step 9 currently supports primary_model=mobilenet_v3 only.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "final_refinement_config.json").open("w") as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=2)

    status = {
        "primary_model": args.primary_model,
        "n_total_pairs": "",
        "n_high_confidence_pairs": "",
        "n_core_high_confidence_pairs": "",
        "best_metric_by_evidence_score": "",
        "best_metric_weight": "",
        "n_error_related_pairs": "",
        "n_cross_model_supported_pairs": "",
        "n_cross_dataset_supported_pairs": "",
        "n_same_clinical_group_pairs": "",
        "n_refined_network_edges": "",
        "step9_success": False,
        "error_message": "",
    }
    errors = []
    try:
        _, ok, msg = run_input_check(input_files(args.results_dir, args.primary_model), args.output_dir)
        if msg:
            errors.append(msg)
        if not ok:
            raise ValueError("Required Step 9 inputs are missing or unreadable. See final_refinement_input_check.csv.")

        metric_scores, weights = metric_evidence_scores(args.results_dir, args.primary_model, args.output_dir)
        pair_scores, high_pairs, edges = disease_pair_scores(args.results_dir, args.primary_model, weights, args.output_dir)

        best = weights.sort_values("refined_weight", ascending=False).iloc[0]
        status.update(
            {
                "n_total_pairs": int(len(pair_scores)),
                "n_high_confidence_pairs": int(len(high_pairs)),
                "n_core_high_confidence_pairs": int(high_pairs["core_high_confidence_pair"].sum()),
                "best_metric_by_evidence_score": best["metric"],
                "best_metric_weight": float(best["refined_weight"]),
                "n_error_related_pairs": int(pair_scores["error_related_similarity_pair"].sum()),
                "n_cross_model_supported_pairs": int((pair_scores["cross_model_component"] > 0).sum()),
                "n_cross_dataset_supported_pairs": int((pair_scores["cross_dataset_component"] > 0).sum()),
                "n_same_clinical_group_pairs": int(pair_scores["same_clinical_group"].sum()),
                "n_refined_network_edges": int(len(edges)),
                "step9_success": True,
            }
        )
        write_method_ready_tables(args.output_dir, metric_scores, weights, pair_scores, status)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

    status["error_message"] = " | ".join(errors)
    pd.DataFrame([status]).to_csv(args.output_dir / "final_output_summary.csv", index=False)
    print(f"Saved Step 9 outputs to: {args.output_dir}", flush=True)
    if status["error_message"]:
        print(f"Notes/errors: {status['error_message']}", flush=True)


if __name__ == "__main__":
    main()
