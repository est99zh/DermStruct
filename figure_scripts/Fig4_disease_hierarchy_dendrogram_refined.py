from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from scipy.cluster.hierarchy import dendrogram


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
RESULTS_DIR = PROJECT_DIR / "results"
PRIMARY_MODEL = "mobilenet_v3"

LINKAGE_PATH = RESULTS_DIR / "primary_structure" / PRIMARY_MODEL / "hierarchical_linkage_matrix.csv"
CENTROID_META_PATH = RESULTS_DIR / "embeddings" / PRIMARY_MODEL / f"{PRIMARY_MODEL}_disease_centroid_metadata.csv"
CLINICAL_GROUP_PATH = RESULTS_DIR / "data_audit" / "clinical_group_mapping.csv"

OUTPUT_DIR = RESULTS_DIR / "paper_figures_refined"
SCRIPT_DIR = OUTPUT_DIR / "scripts"
OUTPUT_PNG = OUTPUT_DIR / "Fig4_disease_hierarchy_dendrogram_refined.png"
OUTPUT_PDF = OUTPUT_DIR / "Fig4_disease_hierarchy_dendrogram_refined.pdf"

GROUP_COLORS = {
    "Inflammatory": "#65517D",
    "Benign lesion": "#10739E",
    "Benign": "#10739E",
    "Malignant": "#BC63B0",
    "Precancerous": "#D7B8E8",
    "Infectious": "#23445D",
    "Infection": "#23445D",
    "Normal": "#8E93AF",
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
            "axes.labelsize": 12.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 10.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def load_linkage_matrix() -> np.ndarray:
    if not LINKAGE_PATH.exists():
        raise FileNotFoundError(f"Linkage matrix not found: {LINKAGE_PATH}")
    df = pd.read_csv(LINKAGE_PATH)
    required = {"cluster_1", "cluster_2", "distance", "sample_count"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in linkage matrix: {missing}")
    z = df[["cluster_1", "cluster_2", "distance", "sample_count"]].to_numpy(dtype=float)
    if z.shape != (14, 4):
        raise ValueError(f"Expected linkage shape (14, 4) for 15 diseases; found {z.shape}")
    return z


def load_labels_and_groups() -> tuple[list[str], dict[str, str]]:
    if not CENTROID_META_PATH.exists():
        raise FileNotFoundError(f"Centroid metadata not found: {CENTROID_META_PATH}")
    meta = pd.read_csv(CENTROID_META_PATH)
    required = {"class_name", "class_index", "clinical_group"}
    missing = sorted(required - set(meta.columns))
    if missing:
        raise ValueError(f"Missing columns in centroid metadata: {missing}")
    meta = meta.sort_values("class_index").reset_index(drop=True)
    if len(meta) != 15:
        raise ValueError(f"Expected 15 disease labels; found {len(meta)}")

    group_map = dict(zip(meta["class_name"], meta["clinical_group"]))
    if CLINICAL_GROUP_PATH.exists():
        group_df = pd.read_csv(CLINICAL_GROUP_PATH)
        if {"disease_label", "clinical_group"}.issubset(group_df.columns):
            group_map.update(dict(zip(group_df["disease_label"], group_df["clinical_group"])))
    return meta["class_name"].tolist(), group_map


def group_color(group: str) -> str:
    return GROUP_COLORS.get(str(group), "#8E93AF")


def main() -> None:
    configure_style()
    z = load_linkage_matrix()
    labels, group_map = load_labels_and_groups()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=600)
    dendro = dendrogram(
        z,
        labels=labels,
        orientation="right",
        color_threshold=0,
        above_threshold_color="#23445D",
        link_color_func=lambda _: "#23445D",
        leaf_font_size=10,
        ax=ax,
    )

    # Make every branch line complete and visually consistent.
    for collection in ax.collections:
        collection.set_linewidth(1.45)
        collection.set_color("#23445D")
        collection.set_alpha(1.0)
        collection.set_antialiased(True)
        try:
            collection.set_capstyle("butt")
            collection.set_joinstyle("miter")
        except Exception:
            pass

    max_distance = float(np.max(z[:, 2]))
    ax.set_xlim(-max_distance * 0.105, max_distance * 1.05)
    ax.set_xlabel("Linkage distance")
    ax.set_title("Hierarchical Clustering of AI-Derived Disease Representations", pad=14)

    # Leaf coordinates in scipy dendrogram are 5, 15, 25... in displayed order.
    displayed_labels = dendro["ivl"]
    y_positions = np.arange(5, 10 * len(displayed_labels) + 5, 10)
    bar_x0 = -max_distance * 0.082
    bar_w = max_distance * 0.025
    for y, disease in zip(y_positions, displayed_labels):
        group = group_map.get(disease, "Other")
        ax.add_patch(
            Rectangle(
                (bar_x0, y - 3.15),
                bar_w,
                6.3,
                facecolor=group_color(group),
                edgecolor="white",
                linewidth=0.45,
                clip_on=False,
                zorder=4,
            )
        )

    ax.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.55)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, width=0.7)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.spines["bottom"].set_color("#333333")

    legend_order = [
        ("Inflammatory", "#65517D"),
        ("Infectious", "#23445D"),
        ("Benign lesion", "#10739E"),
        ("Precancerous", "#D7B8E8"),
        ("Malignant", "#BC63B0"),
        ("Normal", "#8E93AF"),
    ]
    handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, color in legend_order]
    legend = ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#D9D9D9",
        columnspacing=0.72,
        handlelength=1.2,
        handletextpad=0.35,
        borderpad=0.32,
    )
    legend.get_frame().set_linewidth(0.7)

    fig.savefig(OUTPUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUTPUT_PDF, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    try:
        shutil.copy2(Path(__file__), SCRIPT_DIR / "Fig4_disease_hierarchy_dendrogram_refined.py")
    except Exception:
        pass

    print(f"Input linkage: {LINKAGE_PATH}")
    print(f"Input labels: {CENTROID_META_PATH}")
    print(f"Saved: {OUTPUT_PNG}")
    print(f"Saved: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
