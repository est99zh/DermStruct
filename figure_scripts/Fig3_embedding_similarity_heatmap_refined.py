from __future__ import annotations

import shutil
from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
RESULTS_DIR = PROJECT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "paper_figures_refined"
SCRIPT_DIR = OUTPUT_DIR / "scripts"
OUTPUT_PNG = OUTPUT_DIR / "Fig3_embedding_similarity_heatmap_refined.png"
OUTPUT_PDF = OUTPUT_DIR / "Fig3_embedding_similarity_heatmap_refined.pdf"
OUTPUT_ABBR_PNG = OUTPUT_DIR / "Fig3_embedding_similarity_heatmap_refined_with_abbreviations.png"
OUTPUT_ABBR_PDF = OUTPUT_DIR / "Fig3_embedding_similarity_heatmap_refined_with_abbreviations.pdf"

PRIMARY_MODEL = "mobilenet_v3"
INPUTS = {
    "Cosine similarity": RESULTS_DIR / "similarity" / PRIMARY_MODEL / f"{PRIMARY_MODEL}_cosine_similarity_matrix.csv",
    "Euclidean min-max similarity": RESULTS_DIR / "similarity" / PRIMARY_MODEL / f"{PRIMARY_MODEL}_euclidean_minmax_similarity_matrix.csv",
}
FALLBACK_OLD_INPUTS = {
    "Cosine similarity": RESULTS_DIR / "disease_similarity_embedding_cosine_l2(1).csv",
    "Euclidean min-max similarity": RESULTS_DIR / "disease_similarity_embedding_euclidean(1).csv",
}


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
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def read_matrix(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required similarity matrix not found: {path}")
    df = pd.read_csv(path, index_col=0)
    if df.shape[0] != df.shape[1]:
        raise ValueError(f"Similarity matrix must be square: {path}, shape={df.shape}")
    if list(df.index) != list(df.columns):
        missing = set(df.index).symmetric_difference(set(df.columns))
        if missing:
            raise ValueError(f"Row/column labels do not match in {path}: {sorted(missing)}")
        df = df.loc[df.index, df.index]
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        raise ValueError(f"NaN or nonnumeric values found in {path}")
    return df


def load_inputs() -> tuple[dict[str, pd.DataFrame], dict[str, Path]]:
    matrices = {}
    sources = {}
    for title, path in INPUTS.items():
        if not path.exists() and title in FALLBACK_OLD_INPUTS and FALLBACK_OLD_INPUTS[title].exists():
            path = FALLBACK_OLD_INPUTS[title]
        matrices[title] = read_matrix(path)
        sources[title] = path

    labels = list(next(iter(matrices.values())).index)
    for title, df in matrices.items():
        if set(df.index) != set(labels):
            raise ValueError(f"{title} disease labels do not match the first matrix.")
        matrices[title] = df.loc[labels, labels]
    return matrices, sources


def clustered_order(matrices: dict[str, pd.DataFrame]) -> list[str]:
    labels = list(next(iter(matrices.values())).index)
    similarity_stack = np.stack([df.to_numpy(dtype=float) for df in matrices.values()], axis=0)
    mean_similarity = np.nanmean(similarity_stack, axis=0)
    mean_similarity = np.clip((mean_similarity + mean_similarity.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(mean_similarity, 1.0)
    distance = 1.0 - mean_similarity
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    z = linkage(condensed, method="average")
    order = leaves_list(z)
    return [labels[i] for i in order]


SHORT_LABELS = {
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


def wrap_labels(labels: list[str]) -> list[str]:
    return [SHORT_LABELS.get(label, fill(label, width=12, break_long_words=False)) for label in labels]


def draw_heatmap(ax: plt.Axes, matrix: pd.DataFrame, title: str, show_y: bool) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "paper_similarity",
        ["#F5E6EB", "#ECE6FA", "#D7B8E8", "#BC63B0", "#65517D", "#23445D"],
    )
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
    labels = wrap_labels(list(matrix.index))
    n = len(labels)

    ax.set_title(title, pad=6, fontsize=11.4, loc="center")
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=8.4)
    ax.set_yticks(np.arange(n))
    if show_y:
        ax.set_yticklabels(labels, fontsize=8.4)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=2.5, width=0.6)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.65)

    cax = ax.inset_axes([1.035, 0.00, 0.035, 1.00])
    cb = plt.colorbar(im, cax=cax)
    cb.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
    cb.set_ticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    cb.ax.tick_params(labelsize=8.4, length=2.3, width=0.55)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor("#333333")


def make_figure(
    matrices: dict[str, pd.DataFrame],
    output_png: Path,
    output_pdf: Path,
    include_abbreviations: bool,
) -> None:
    bottom = 0.20 if include_abbreviations else 0.16
    fig = plt.figure(figsize=(7.4, 5.8), dpi=600)
    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[1.0, 1.0],
        wspace=0.34,
        left=0.12,
        right=0.94,
        bottom=bottom,
        top=0.90,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    titles = list(matrices.keys())
    draw_heatmap(ax1, matrices[titles[0]], "A. Cosine similarity", show_y=True)
    draw_heatmap(ax2, matrices[titles[1]], "B. Euclidean similarity", show_y=False)

    if include_abbreviations:
        abbreviation_key = (
            "Abbreviations: AK, actinic keratosis; BCC, basal cell carcinoma; CP, chickenpox; "
            "DF, dermatofibroma; DE, dyshidrotic eczema; MEL, melanoma; NF, nail fungus; "
            "NV, nevus; NS, normal skin; PBK, pigmented benign keratosis; RW, ringworm; "
            "SK, seborrheic keratosis; SCC, squamous cell carcinoma; VL, vascular lesion."
        )
        fig.text(
            0.12,
            0.055,
            abbreviation_key,
            ha="left",
            va="bottom",
            fontsize=7.4,
            color="#555555",
            wrap=True,
        )

    fig.savefig(output_png, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    configure_style()
    matrices, sources = load_inputs()
    order = clustered_order(matrices)
    matrices = {title: df.loc[order, order] for title, df in matrices.items()}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    make_figure(matrices, OUTPUT_PNG, OUTPUT_PDF, include_abbreviations=False)
    make_figure(matrices, OUTPUT_ABBR_PNG, OUTPUT_ABBR_PDF, include_abbreviations=True)

    try:
        shutil.copy2(Path(__file__), SCRIPT_DIR / "Fig3_embedding_similarity_heatmap_refined.py")
    except Exception:
        pass

    print("Input data:")
    for title, path in sources.items():
        print(f"  {title}: {path}")
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_PDF}")
    print(f"Saved: {OUTPUT_ABBR_PNG}")
    print(f"Saved: {OUTPUT_ABBR_PDF}")


if __name__ == "__main__":
    main()
