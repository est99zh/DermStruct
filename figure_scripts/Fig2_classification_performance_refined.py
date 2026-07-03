from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
RESULTS_DIR = PROJECT_DIR / "results"
INPUT_CANDIDATES = [
    RESULTS_DIR / "classification" / "model_comparison_metrics(2).csv",
    RESULTS_DIR / "classification" / "model_comparison_metrics.csv",
]
BEST_SUMMARY_CANDIDATES = [
    RESULTS_DIR / "classification" / "best_model_summary(1).txt",
    RESULTS_DIR / "classification" / "best_model_summary.txt",
]
OUTPUT_DIR = RESULTS_DIR / "paper_figures_refined"
SCRIPT_DIR = OUTPUT_DIR / "scripts"
OUTPUT_PNG = OUTPUT_DIR / "Fig2_classification_performance_refined.png"
OUTPUT_PDF = OUTPUT_DIR / "Fig2_classification_performance_refined.pdf"

MODEL_ORDER = ["MobileNetV3", "DenseNet121", "EfficientNetB0", "ResNet50", "MobileNetV2"]
METRICS = [
    ("accuracy", "Accuracy", "#65517D"),
    ("macro_f1", "Macro-F1", "#BC63B0"),
    ("weighted_f1", "Weighted-F1", "#10739E"),
]


def find_existing(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("None of these files exist: " + ", ".join(str(p) for p in candidates))


def detect_primary_model() -> str:
    for path in BEST_SUMMARY_CANDIDATES:
        if not path.exists():
            continue
        text = path.read_text(errors="ignore")
        for line in text.splitlines():
            if line.lower().startswith("primary model:"):
                return line.split(":", 1)[1].strip()
    return "MobileNetV3"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": ["Verdana", "Arial", "DejaVu Sans"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#333333",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#333333",
            "axes.titlesize": 17,
            "axes.titleweight": "bold",
            "axes.labelsize": 12.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def main() -> None:
    metrics_path = find_existing(INPUT_CANDIDATES)
    df = pd.read_csv(metrics_path)
    required_cols = {"model", *[m[0] for m in METRICS]}
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {metrics_path}: {missing}")

    plot_df = df[df["model"].isin(MODEL_ORDER)].copy()
    if plot_df["model"].nunique() != len(MODEL_ORDER):
        found = sorted(plot_df["model"].unique())
        raise ValueError(f"Expected 5 retained CNN models. Found: {found}")
    plot_df["model"] = pd.Categorical(plot_df["model"], categories=MODEL_ORDER, ordered=True)
    plot_df = plot_df.sort_values("model").reset_index(drop=True)

    primary_model = detect_primary_model()
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    values = plot_df[[m[0] for m in METRICS]].to_numpy(dtype=float)
    y_min_data = float(np.nanmin(values))
    y_max_data = float(np.nanmax(values))
    y_min = max(0.0, np.floor((y_min_data - 0.006) * 1000) / 1000)
    y_max = min(1.0, np.ceil((y_max_data + 0.004) * 1000) / 1000)

    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=600)
    x = np.arange(len(plot_df))
    width = 0.22
    offsets = np.linspace(-width, width, len(METRICS))

    if primary_model in plot_df["model"].astype(str).tolist():
        idx = plot_df.index[plot_df["model"].astype(str) == primary_model][0]
        ax.add_patch(
            Rectangle(
                (idx - 0.46, y_min),
                0.92,
                y_max - y_min,
                facecolor="#ECE6FA",
                edgecolor="#65517D",
                linewidth=1.1,
                alpha=0.42,
                zorder=0,
            )
        )

    for offset, (col, label, color) in zip(offsets, METRICS):
        bars = ax.bar(
            x + offset,
            plot_df[col].astype(float),
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        for bar, val in zip(bars, plot_df[col].astype(float)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.00055,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                color="#333333",
                rotation=0,
                zorder=5,
            )

    if primary_model in plot_df["model"].astype(str).tolist():
        idx = plot_df.index[plot_df["model"].astype(str) == primary_model][0]
        ax.text(
            idx,
            y_max - 0.001,
            "Primary",
            ha="center",
            va="top",
            fontsize=10.2,
            color="#65517D",
            fontweight="bold",
            zorder=6,
        )

    ax.set_title("Classification Performance Across CNN Models", pad=16)
    ax.set_ylabel("Performance score")
    ax.set_xlabel("")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["model"].astype(str), rotation=18, ha="right")
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-0.65, len(plot_df) - 0.35)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7, alpha=0.55, zorder=1)
    ax.grid(axis="x", visible=False)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(0.9)
        ax.spines[spine].set_color("#333333")

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#D9D9D9",
        handlelength=1.2,
        columnspacing=1.6,
    )
    legend.get_frame().set_linewidth(0.7)

    ax.text(
        0.005,
        -0.23,
        "Note: y-axis is truncated to show high-score differences; values are test-set metrics.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        color="#666666",
    )

    fig.savefig(OUTPUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUTPUT_PDF, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    print(f"Input data: {metrics_path}")
    print(f"Primary model: {primary_model}")
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
