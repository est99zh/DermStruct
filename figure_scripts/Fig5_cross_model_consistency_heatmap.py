from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


INPUT_CSV = Path(
    "/Users/jingxizhang/Desktop/skin_disease_structure_experiment/results/"
    "cross_model_structure/cross_model_similarity_correlation.csv"
)
OUTPUT_DIR = Path("paper_figures_refined")
OUTPUT_PDF = OUTPUT_DIR / "Fig5_cross_model_consistency_heatmap.pdf"
OUTPUT_PNG = OUTPUT_DIR / "Fig5_cross_model_consistency_heatmap.png"

METRIC = "euclidean_inverse_similarity"
MODEL_ORDER = [
    ("mobilenet_v3", "MobileNetV3"),
    ("densenet121", "DenseNet121"),
    ("efficientnet_b0", "EfficientNetB0"),
    ("resnet50", "ResNet50"),
    ("mobilenet_v2", "MobileNetV2"),
]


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
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.labelsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.025,
        }
    )


def build_matrix() -> pd.DataFrame:
    df = pd.read_csv(INPUT_CSV)
    required = {"metric", "model_i", "model_j", "pearson_r", "spearman_r"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {INPUT_CSV}: {sorted(missing)}")

    metric_df = df[df["metric"].eq(METRIC)].copy()
    if metric_df.empty:
        raise ValueError(f"Metric {METRIC!r} not found. Available metrics: {sorted(df['metric'].dropna().unique())}")

    model_keys = [key for key, _ in MODEL_ORDER]
    display = {key: label for key, label in MODEL_ORDER}
    matrix = pd.DataFrame(np.eye(len(model_keys)), index=model_keys, columns=model_keys, dtype=float)
    for _, row in metric_df.iterrows():
        a = row["model_i"]
        b = row["model_j"]
        if a in model_keys and b in model_keys:
            matrix.loc[a, b] = float(row["pearson_r"])
            matrix.loc[b, a] = float(row["pearson_r"])
    return matrix.rename(index=display, columns=display)


def plot_heatmap(matrix: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cmap = LinearSegmentedColormap.from_list(
        "soft_purple_blue",
        ["#F5E6EB", "#ECE6FA", "#BC63B0", "#65517D", "#23445D"],
        N=256,
    )

    fig = plt.figure(figsize=(3.5, 3.2), dpi=300)
    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[1.0, 0.055],
        left=0.18,
        right=0.93,
        bottom=0.24,
        top=0.975,
        wspace=0.06,
    )
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])

    values = matrix.to_numpy(float)
    n = values.shape[0]
    mesh = ax.pcolormesh(
        np.arange(n + 1),
        np.arange(n + 1),
        values,
        cmap=cmap,
        vmin=0,
        vmax=1,
        edgecolors="white",
        linewidth=0.65,
        shading="flat",
    )
    ax.set_aspect("equal")
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_xticklabels(matrix.columns, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(matrix.index, rotation=0)
    ax.tick_params(axis="both", length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n):
        for j in range(n):
            val = values[i, j]
            text_color = "white" if val >= 0.60 else "#333333"
            ax.text(j + 0.5, i + 0.5, f"{val:.3f}", ha="center", va="center", fontsize=6.7, color=text_color)

    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label("Pearson correlation", fontsize=7.2, labelpad=3)
    cbar.set_ticks([0.00, 0.25, 0.50, 0.75, 1.00])
    cbar.ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    cbar.ax.tick_params(labelsize=6.8, length=2, width=0.45, pad=1.5)
    cbar.outline.set_linewidth(0.45)

    fig.savefig(OUTPUT_PDF, bbox_inches="tight", pad_inches=0.025)
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def main() -> None:
    set_style()
    matrix = build_matrix()
    plot_heatmap(matrix)
    offdiag = matrix.to_numpy(float)[~np.eye(len(matrix), dtype=bool)]
    print(f"input_csv={INPUT_CSV}")
    print(f"metric={METRIC}")
    print("correlation_type=Pearson")
    print(matrix.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"offdiag_mean={offdiag.mean():.3f}")
    print(f"offdiag_min={offdiag.min():.3f}")
    print(f"offdiag_max={offdiag.max():.3f}")
    print(f"output_pdf={OUTPUT_PDF.resolve()}")
    print(f"output_png={OUTPUT_PNG.resolve()}")


if __name__ == "__main__":
    main()
