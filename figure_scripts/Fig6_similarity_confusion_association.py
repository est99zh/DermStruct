from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr, spearmanr, t


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
ERROR_DIR = PROJECT_DIR / "results" / "error_association"
FIG_DIR = PROJECT_DIR / "results" / "paper_figures_refined"
SCRIPT_DIR = FIG_DIR / "scripts"

PAIR_TABLE = ERROR_DIR / "mobilenet_v3_similarity_confusion_pair_table.csv"
CORR_TABLE = ERROR_DIR / "primary_model_similarity_confusion_correlation.csv"
TOP_CONFUSED = ERROR_DIR / "top_confused_pairs_mobilenet_v3.csv"
OUTPUT_PDF = FIG_DIR / "Fig6_similarity_confusion_association.pdf"
OUTPUT_PNG = FIG_DIR / "Fig6_similarity_confusion_association.png"
SUMMARY_TXT = FIG_DIR / "similarity_confusion_plot_summary.txt"
KEY_RESULTS_CSV = FIG_DIR / "similarity_confusion_key_results.csv"

SIM_FIELD = "euclidean_inverse_similarity"
CONF_FIELD = "confusion_similarity"

ABBR = {
    "Acne": "ACNE",
    "Actinic Keratosis": "AK",
    "Basal Cell Carcinoma": "BCC",
    "Chickenpox": "CP",
    "Dermatofibroma": "DF",
    "Dyshidrotic Eczema": "DE",
    "Melanoma": "MEL",
    "Nail Fungus": "NF",
    "Nevus": "NV",
    "Normal Skin": "NS",
    "Pigmented Benign Keratosis": "PBK",
    "Ringworm": "RW",
    "Seborrheic Keratosis": "SK",
    "Squamous Cell Carcinoma": "SCC",
    "Vascular Lesion": "VL",
}

LABEL_CANDIDATES = [
    ("Actinic Keratosis", "Squamous Cell Carcinoma"),
    ("Melanoma", "Nevus"),
    ("Melanoma", "Pigmented Benign Keratosis"),
    ("Melanoma", "Seborrheic Keratosis"),
    ("Acne", "Dyshidrotic Eczema"),
]

LABEL_OFFSETS = {
    "AK-SCC": (0.0010, 0.0042),
    "MEL-NV": (-0.0060, 0.0026),
    "MEL-PBK": (-0.0024, -0.0048),
    "MEL-SK": (0.0025, 0.0030),
    "ACNE-DE": (-0.0072, 0.0040),
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#333333",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#333333",
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
        }
    )


def canonical_pair(a: str, b: str) -> str:
    return " || ".join(sorted([a, b]))


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    pair_df = pd.read_csv(PAIR_TABLE)
    required = {"model", "disease_i", "disease_j", SIM_FIELD, CONF_FIELD}
    missing = required - set(pair_df.columns)
    if missing:
        raise ValueError(f"Pair table missing required columns: {sorted(missing)}")
    pair_df = pair_df[pair_df["model"].eq("mobilenet_v3")].copy()
    pair_df["canonical_pair"] = [canonical_pair(a, b) for a, b in zip(pair_df["disease_i"], pair_df["disease_j"])]
    if len(pair_df) != 105:
        raise ValueError(f"Expected 105 unordered disease pairs for MobileNetV3, found {len(pair_df)}")
    if pair_df["canonical_pair"].nunique() != 105:
        raise ValueError("Disease pairs are not unique unordered pairs.")

    corr = pd.read_csv(CORR_TABLE)
    corr_row = corr[corr["predictor_metric"].eq(SIM_FIELD) & corr["outcome_metric"].eq(CONF_FIELD)]
    if corr_row.empty:
        raise ValueError(f"Could not find {SIM_FIELD} vs {CONF_FIELD} in {CORR_TABLE}")
    return pair_df, corr_row.iloc[0]


def compute_stats(pair_df: pd.DataFrame, corr_row: pd.Series) -> dict[str, float]:
    x = pair_df[SIM_FIELD].to_numpy(float)
    y = pair_df[CONF_FIELD].to_numpy(float)
    pr = pearsonr(x, y)
    sr = spearmanr(x, y)
    lr = linregress(x, y)
    return {
        "n_pairs": int(len(pair_df)),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "r_squared": float(lr.rvalue**2),
        "slope": float(lr.slope),
        "intercept": float(lr.intercept),
        "csv_pearson_r": float(corr_row["pearson_r"]),
        "csv_spearman_r": float(corr_row["spearman_r"]),
        "csv_r_squared": float(corr_row["linear_r_squared"]),
    }


def regression_ci(x: np.ndarray, y: np.ndarray, x_grid: np.ndarray, slope: float, intercept: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    y_hat = intercept + slope * x_grid
    residual = y - (intercept + slope * x)
    s_err = np.sqrt(np.sum(residual**2) / (n - 2))
    x_mean = np.mean(x)
    ssx = np.sum((x - x_mean) ** 2)
    t_val = t.ppf(0.975, n - 2)
    conf = t_val * s_err * np.sqrt(1 / n + (x_grid - x_mean) ** 2 / ssx)
    return y_hat, y_hat - conf, y_hat + conf


def label_for(a: str, b: str) -> str:
    return f"{ABBR[a]}-{ABBR[b]}"


def selected_annotations(pair_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in LABEL_CANDIDATES:
        mask = pair_df["canonical_pair"].eq(canonical_pair(a, b))
        if not mask.any():
            continue
        row = pair_df[mask].iloc[0].copy()
        row["plot_label"] = label_for(a, b)
        rows.append(row)
    selected = pd.DataFrame(rows)
    top = pd.read_csv(TOP_CONFUSED) if TOP_CONFUSED.exists() else pd.DataFrame()
    if not top.empty:
        top["canonical_pair"] = [canonical_pair(a, b) for a, b in zip(top["disease_i"], top["disease_j"])]
        selected = selected[selected["canonical_pair"].isin(set(top.head(10)["canonical_pair"]))]
    return selected.head(6)


def p_text(p: float) -> str:
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def draw_plot(pair_df: pd.DataFrame, stats: dict[str, float], labels: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    x = pair_df[SIM_FIELD].to_numpy(float)
    y = pair_df[CONF_FIELD].to_numpy(float)
    x_grid = np.linspace(x.min(), x.max(), 200)
    y_hat, lower, upper = regression_ci(x, y, x_grid, stats["slope"], stats["intercept"])

    fig, ax = plt.subplots(figsize=(3.5, 3.05), dpi=300)
    ax.scatter(
        x,
        y,
        s=18,
        color="#65517D",
        alpha=0.62,
        edgecolor="white",
        linewidth=0.25,
        zorder=2,
    )
    ax.fill_between(x_grid, lower, upper, color="#BC63B0", alpha=0.16, linewidth=0, zorder=1)
    ax.plot(x_grid, y_hat, color="#23445D", linewidth=1.15, zorder=3)

    for _, row in labels.iterrows():
        label = str(row["plot_label"])
        dx, dy = LABEL_OFFSETS.get(label, (0.001, 0.002))
        px = float(row[SIM_FIELD])
        py = float(row[CONF_FIELD])
        ax.annotate(
            label.replace("-", "\u2013"),
            xy=(px, py),
            xytext=(px + dx, py + dy),
            fontsize=6.5,
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#7F7F7F", linewidth=0.45, shrinkA=1.0, shrinkB=2.0),
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78),
            clip_on=True,
            zorder=4,
        )

    stat_text = (
        f"Pearson r = {stats['pearson_r']:.3f}\n"
        f"Spearman \u03c1 = {stats['spearman_rho']:.3f}\n"
        f"R\u00b2 = {stats['r_squared']:.3f}\n"
        f"{p_text(stats['pearson_p'])}"
    )
    ax.text(
        0.045,
        0.955,
        stat_text,
        transform=ax.transAxes,
        fontsize=6.8,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D7D7D7", linewidth=0.45, alpha=0.92),
        zorder=5,
    )

    ax.set_xlabel("Inverse Euclidean similarity")
    ax.set_ylabel("Symmetric confusion similarity")
    ax.grid(True, color="#D9D9D9", linewidth=0.45, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="both", length=2.4, width=0.55, pad=2)
    ax.set_xlim(x.min() - 0.0015, x.max() + 0.0035)
    ax.set_ylim(-0.002, max(y.max() + 0.008, 0.062))
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.18, top=0.985)
    fig.savefig(OUTPUT_PDF, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def write_outputs(pair_df: pd.DataFrame, stats: dict[str, float], labels: pd.DataFrame) -> None:
    key = pd.DataFrame(
        [
            {"metric": "n_pairs", "value": stats["n_pairs"]},
            {"metric": "pearson_r", "value": stats["pearson_r"]},
            {"metric": "pearson_p", "value": stats["pearson_p"]},
            {"metric": "spearman_rho", "value": stats["spearman_rho"]},
            {"metric": "spearman_p", "value": stats["spearman_p"]},
            {"metric": "r_squared", "value": stats["r_squared"]},
        ]
    )
    key.to_csv(KEY_RESULTS_CSV, index=False)

    lines = [
        "Similarity-confusion association plot summary",
        "=" * 45,
        f"Data file: {PAIR_TABLE}",
        f"Correlation file: {CORR_TABLE}",
        f"Similarity field: {SIM_FIELD}",
        f"Confusion field: {CONF_FIELD}",
        f"Disease-pair count: {stats['n_pairs']}",
        f"Pearson r: {stats['pearson_r']:.6f}",
        f"Pearson p-value: {stats['pearson_p']:.6g}",
        f"Spearman rho: {stats['spearman_rho']:.6f}",
        f"Spearman p-value: {stats['spearman_p']:.6g}",
        f"R-squared: {stats['r_squared']:.6f}",
        "",
        "Annotated disease pairs:",
    ]
    for _, row in labels.iterrows():
        lines.append(
            f"- {row['plot_label']}: similarity={float(row[SIM_FIELD]):.6f}, "
            f"confusion={float(row[CONF_FIELD]):.6f}, pair={row['disease_i']} -- {row['disease_j']}"
        )
    lines.extend(
        [
            "",
            f"Output PDF: {OUTPUT_PDF}",
            f"Output PNG: {OUTPUT_PNG}",
            f"Key results CSV: {KEY_RESULTS_CSV}",
        ]
    )
    SUMMARY_TXT.write_text("\n".join(lines) + "\n")


def main() -> None:
    set_style()
    pair_df, corr_row = load_data()
    stats = compute_stats(pair_df, corr_row)
    labels = selected_annotations(pair_df)
    draw_plot(pair_df, stats, labels)
    write_outputs(pair_df, stats, labels)
    print(f"n_pairs={stats['n_pairs']}")
    print(f"pearson_r={stats['pearson_r']:.6f}, pearson_p={stats['pearson_p']:.6g}")
    print(f"spearman_rho={stats['spearman_rho']:.6f}, spearman_p={stats['spearman_p']:.6g}")
    print(f"r_squared={stats['r_squared']:.6f}")
    print("annotated_pairs:")
    print(labels[["plot_label", "disease_i", "disease_j", SIM_FIELD, CONF_FIELD]].to_string(index=False))
    print(f"output_pdf={OUTPUT_PDF}")
    print(f"output_png={OUTPUT_PNG}")


if __name__ == "__main__":
    main()
