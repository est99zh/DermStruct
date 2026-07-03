from __future__ import annotations

import os
import shutil
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
RESULTS_DIR = PROJECT_DIR / "results"
EMBEDDING_PATH = RESULTS_DIR / "embeddings" / "mobilenet_v3" / "mobilenet_v3_test_embeddings.npy"
METADATA_PATH = RESULTS_DIR / "embeddings" / "mobilenet_v3" / "mobilenet_v3_test_embedding_metadata.csv"

OUTPUT_DIR = RESULTS_DIR / "paper_figures_refined"
SCRIPT_DIR = OUTPUT_DIR / "scripts"
OUTPUT_UMAP_PNG = OUTPUT_DIR / "Fig5a_umap_by_clinical_group_refined.png"
OUTPUT_UMAP_PDF = OUTPUT_DIR / "Fig5a_umap_by_clinical_group_refined.pdf"
OUTPUT_TSNE_PNG = OUTPUT_DIR / "Fig5b_tsne_by_clinical_group_refined.png"
OUTPUT_TSNE_PDF = OUTPUT_DIR / "Fig5b_tsne_by_clinical_group_refined.pdf"
OUTPUT_TSNE_CENTROID_PNG = OUTPUT_DIR / "Fig5b_tsne_by_clinical_group_with_centroid.png"
OUTPUT_TSNE_CENTROID_PDF = OUTPUT_DIR / "Fig5b_tsne_by_clinical_group_with_centroid.pdf"
COORDINATE_CACHE = OUTPUT_DIR / "Fig5_tuned_umap_tsne_image_level_coordinates_by_group.csv"

SEED = 42
MAX_IMAGES_PER_CLASS = None
PCA_COMPONENTS = 50
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/numba_cache")

DISEASE_ORDER = [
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

DISEASE_COLORS = {
    "Acne": "#65517D",
    "Actinic Keratosis": "#BC63B0",
    "Basal Cell Carcinoma": "#23445D",
    "Chickenpox": "#10739E",
    "Dermatofibroma": "#8E93AF",
    "Dyshidrotic Eczema": "#D7B8E8",
    "Melanoma": "#7A4E91",
    "Nail Fungus": "#1F5F7A",
    "Nevus": "#2A8CA8",
    "Normal Skin": "#A9A0B8",
    "Pigmented Benign Keratosis": "#C97ABB",
    "Ringworm": "#4B3F63",
    "Seborrheic Keratosis": "#6EAFC3",
    "Squamous Cell Carcinoma": "#9E4D9A",
    "Vascular Lesion": "#5E7892",
}

GROUP_ORDER = [
    "inflammatory",
    "infectious",
    "benign_lesion",
    "precancerous",
    "malignant_tumor",
    "normal",
]

GROUP_LABELS = {
    "inflammatory": "Inflammatory",
    "infectious": "Infectious",
    "infection": "Infectious",
    "benign_lesion": "Benign lesion",
    "benign": "Benign lesion",
    "precancerous": "Precancerous",
    "malignant_tumor": "Malignant",
    "malignant": "Malignant",
    "normal": "Normal",
}

GROUP_COLORS = {
    "inflammatory": "#65517D",
    "infectious": "#10739E",
    "infection": "#10739E",
    "benign_lesion": "#BC63B0",
    "benign": "#BC63B0",
    "precancerous": "#23445D",
    "malignant_tumor": "#D07A9B",
    "malignant": "#D07A9B",
    "normal": "#8E93AF",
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
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def load_embeddings() -> tuple[np.ndarray, pd.DataFrame]:
    if not EMBEDDING_PATH.exists():
        raise FileNotFoundError(f"Embedding file not found: {EMBEDDING_PATH}")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Embedding metadata file not found: {METADATA_PATH}")
    embeddings = np.load(EMBEDDING_PATH)
    metadata = pd.read_csv(METADATA_PATH)
    if len(metadata) != embeddings.shape[0]:
        raise ValueError(f"Metadata rows ({len(metadata)}) do not match embeddings ({embeddings.shape[0]}).")
    required = {"class_name", "class_index", "clinical_group", "image_path", "file_name"}
    missing = sorted(required - set(metadata.columns))
    if missing:
        raise ValueError(f"Metadata is missing required columns: {missing}")
    return embeddings, metadata


def stratified_sample(metadata: pd.DataFrame) -> np.ndarray:
    sampled = []
    for disease in DISEASE_ORDER:
        part = metadata[metadata["class_name"] == disease]
        if part.empty:
            continue
        n = len(part) if MAX_IMAGES_PER_CLASS is None else min(MAX_IMAGES_PER_CLASS, len(part))
        sampled.append(part.sample(n=n, random_state=SEED).index.to_numpy())
    return np.concatenate(sampled)


def compute_coordinates() -> pd.DataFrame:
    embeddings, metadata = load_embeddings()
    sample_idx = stratified_sample(metadata)
    sampled_meta = metadata.loc[sample_idx].reset_index(drop=True).copy()
    sampled_embeddings = embeddings[sample_idx]

    pca_dim = min(PCA_COMPONENTS, sampled_embeddings.shape[1], sampled_embeddings.shape[0] - 1)
    pca_features = PCA(n_components=pca_dim, random_state=SEED).fit_transform(sampled_embeddings)

    import umap  # type: ignore

    umap_xy = umap.UMAP(
        n_components=2,
        random_state=SEED,
        n_neighbors=30,
        min_dist=0.10,
        metric="cosine",
        spread=1.0,
    ).fit_transform(pca_features)

    tsne_kwargs = {
        "n_components": 2,
        "random_state": SEED,
        "perplexity": 35,
        "early_exaggeration": 12,
        "init": "pca",
        "learning_rate": "auto",
        "metric": "euclidean",
    }
    if "max_iter" in inspect.signature(TSNE).parameters:
        tsne_kwargs["max_iter"] = 1500
    else:
        tsne_kwargs["n_iter"] = 1500
    tsne_xy = TSNE(**tsne_kwargs).fit_transform(pca_features)

    rows = []
    for method, coords in [("umap", umap_xy), ("tsne", tsne_xy)]:
        part = sampled_meta.copy()
        part["method"] = method
        part["x"] = coords[:, 0]
        part["y"] = coords[:, 1]
        part["sampled_for_figure"] = True
        rows.append(part)
    coords_df = pd.concat(rows, ignore_index=True)
    keep = [
        "method",
        "image_path",
        "file_name",
        "class_name",
        "class_index",
        "clinical_group",
        "x",
        "y",
        "sampled_for_figure",
    ]
    coords_df[keep].to_csv(COORDINATE_CACHE, index=False)
    return coords_df[keep]


def load_or_compute_coordinates() -> pd.DataFrame:
    if COORDINATE_CACHE.exists():
        df = pd.read_csv(COORDINATE_CACHE)
        if {"umap", "tsne"}.issubset(set(df["method"])) and not df[["x", "y"]].isna().any().any():
            return df
    return compute_coordinates()


def pad_limits(series: pd.Series) -> tuple[float, float]:
    low = float(series.min())
    high = float(series.max())
    pad = max((high - low) * 0.055, 0.3)
    return low - pad, high + pad


def draw_panel(
    df: pd.DataFrame,
    title: str,
    output_png: Path,
    output_pdf: Path,
    show_centroids: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.15), dpi=600)
    present_groups = set(df["clinical_group"].astype(str))
    for group in GROUP_ORDER:
        matching = [g for g in present_groups if GROUP_LABELS.get(g, g) == GROUP_LABELS.get(group, group)]
        if not matching and group not in present_groups:
            continue
        part = df[df["clinical_group"].isin(matching or [group])]
        if part.empty:
            continue
        ax.scatter(
            part["x"],
            part["y"],
            s=3.7,
            marker="o",
            color=GROUP_COLORS[group],
            edgecolor="none",
            alpha=0.54,
            rasterized=True,
            zorder=2,
        )

    if show_centroids:
        for group in GROUP_ORDER:
            matching = [g for g in present_groups if GROUP_LABELS.get(g, g) == GROUP_LABELS.get(group, group)]
            if not matching and group not in present_groups:
                continue
            part = df[df["clinical_group"].isin(matching or [group])]
            if part.empty:
                continue
            ax.scatter(
                part["x"].mean(),
                part["y"].mean(),
                s=12,
                marker="o",
                color=GROUP_COLORS[group],
                edgecolor="white",
                linewidth=0.9,
                alpha=0.96,
                zorder=5,
            )

    ax.set_title(title, pad=8)
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.set_xlim(*pad_limits(df["x"]))
    ax.set_ylim(*pad_limits(df["y"]))
    ax.grid(False)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(0.85)
        ax.spines[spine].set_color("#333333")

    handles = []
    for group in GROUP_ORDER:
        matching = [g for g in present_groups if GROUP_LABELS.get(g, g) == GROUP_LABELS.get(group, group)]
        if matching or group in present_groups:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=GROUP_COLORS[group],
                    markeredgecolor="none",
                    markersize=4.6,
                    label=GROUP_LABELS[group],
                )
            )
    legend = ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.015, 0.5),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#D9D9D9",
        handletextpad=0.35,
        borderpad=0.35,
    )
    legend.get_frame().set_linewidth(0.7)

    fig.subplots_adjust(left=0.12, right=0.78, top=0.88, bottom=0.13)
    fig.savefig(output_png, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    configure_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_or_compute_coordinates()

    draw_panel(df[df["method"] == "umap"], "UMAP by Clinical Group", OUTPUT_UMAP_PNG, OUTPUT_UMAP_PDF)
    draw_panel(df[df["method"] == "tsne"], "t-SNE by Clinical Group", OUTPUT_TSNE_PNG, OUTPUT_TSNE_PDF)
    draw_panel(
        df[df["method"] == "tsne"],
        "t-SNE by Clinical Group",
        OUTPUT_TSNE_CENTROID_PNG,
        OUTPUT_TSNE_CENTROID_PDF,
        show_centroids=True,
    )

    try:
        shutil.copy2(Path(__file__), SCRIPT_DIR / "Fig5_umap_tsne_clinical_group_refined.py")
    except Exception:
        pass

    print(f"Input embeddings: {EMBEDDING_PATH}")
    print(f"Input metadata: {METADATA_PATH}")
    print(f"Coordinate cache: {COORDINATE_CACHE}")
    print(f"Saved: {OUTPUT_UMAP_PNG}")
    print(f"Saved: {OUTPUT_UMAP_PDF}")
    print(f"Saved: {OUTPUT_TSNE_PNG}")
    print(f"Saved: {OUTPUT_TSNE_PDF}")
    print(f"Saved: {OUTPUT_TSNE_CENTROID_PNG}")
    print(f"Saved: {OUTPUT_TSNE_CENTROID_PDF}")


if __name__ == "__main__":
    main()
