from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score


PROJECT_DIR = Path("/Users/jingxizhang/Desktop/skin_disease_structure_experiment")
ERROR_DIR = PROJECT_DIR / "results" / "error_association"
PAIR_TABLE = ERROR_DIR / "mobilenet_v3_similarity_confusion_pair_table.csv"

FIG_DIR = PROJECT_DIR / "results" / "paper_figures_refined"
SCRIPT_DIR = FIG_DIR / "scripts"
OUTPUT_BASE = FIG_DIR / "Fig6_logistic_probability_curve_refined"
SUMMARY_TXT = FIG_DIR / "Fig6_logistic_probability_curve_refined_summary.txt"

MODEL = "mobilenet_v3"
X_FIELD = "euclidean_inverse_similarity"
Y_FIELD = "confusion_similarity"

COLORS = {
    "deep_purple": "#65517D",
    "purple_pink": "#BC63B0",
    "blue_green": "#10739E",
    "light_pink": "#F5E6EB",
    "text": "#333333",
    "grid": "#D9D9D9",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.edgecolor": COLORS["text"],
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((str(a), str(b))))


def load_real_pair_data() -> pd.DataFrame:
    df = pd.read_csv(PAIR_TABLE)
    if "model" in df.columns:
        df = df[df["model"].astype(str).str.lower() == MODEL].copy()

    required = {"disease_i", "disease_j", X_FIELD, Y_FIELD}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in pair table: {sorted(missing)}")

    df["pair_key"] = df.apply(lambda r: pair_key(r["disease_i"], r["disease_j"]), axis=1)
    if (df["disease_i"] == df["disease_j"]).any():
        raise ValueError("Input contains diagonal disease pairs.")
    if df["pair_key"].duplicated().any():
        raise ValueError("Input contains duplicated unordered disease pairs.")
    if len(df) != 105:
        raise ValueError(f"Expected 105 unordered disease pairs, found {len(df)}.")
    if df[[X_FIELD, Y_FIELD]].isna().any().any():
        raise ValueError("Input contains NaN values in similarity/confusion columns.")

    df["confusion_present"] = (df[Y_FIELD] > 0).astype(int)
    return df


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def fit_logistic(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    x_mean = float(x.mean())
    x_sd = float(x.std(ddof=0))
    x_std = (x - x_mean) / x_sd
    X = np.column_stack([np.ones(len(x_std)), x_std])

    def nll(beta: np.ndarray) -> float:
        eta = X @ beta
        return float(np.sum(np.logaddexp(0, eta) - y * eta))

    result = optimize.minimize(nll, np.zeros(2), method="BFGS")
    if not result.success:
        raise RuntimeError(f"Logistic regression failed: {result.message}")

    beta = result.x
    p_hat = sigmoid(X @ beta)
    W = p_hat * (1 - p_hat)
    hess = X.T @ (W[:, None] * X)
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    p_values = 2 * stats.norm.sf(np.abs(z))
    ll_full = -nll(beta)
    null_p = y.mean()
    ll_null = float(np.sum(y * np.log(null_p) + (1 - y) * np.log(1 - null_p)))
    lr_stat = 2 * (ll_full - ll_null)

    return {
        "x_mean": x_mean,
        "x_sd": x_sd,
        "beta": beta,
        "se": se,
        "p_values": p_values,
        "cov": cov,
        "auc": float(roc_auc_score(y, p_hat)),
        "lr_stat": float(lr_stat),
        "lr_p": float(stats.chi2.sf(lr_stat, df=1)),
        "pseudo_r2": float(1 - ll_full / ll_null),
    }


def p_text(p_value: float) -> str:
    if p_value < 0.001:
        return "p < 0.001"
    return f"p = {p_value:.3f}"


def draw_curve(df: pd.DataFrame, fit: dict[str, object]) -> None:
    x = df[X_FIELD].to_numpy(float)
    y = df["confusion_present"].to_numpy(int)
    x_grid = np.linspace(x.min(), x.max(), 240)
    x_std_grid = (x_grid - float(fit["x_mean"])) / float(fit["x_sd"])
    Xg = np.column_stack([np.ones(len(x_grid)), x_std_grid])

    beta = np.asarray(fit["beta"], dtype=float)
    cov = np.asarray(fit["cov"], dtype=float)
    eta = Xg @ beta
    pred = sigmoid(eta)
    eta_se = np.sqrt(np.sum((Xg @ cov) * Xg, axis=1))
    ci_low = sigmoid(eta - 1.96 * eta_se)
    ci_high = sigmoid(eta + 1.96 * eta_se)

    beta_similarity = beta[1]
    se_similarity = np.asarray(fit["se"], dtype=float)[1]
    p_similarity = np.asarray(fit["p_values"], dtype=float)[1]
    or_value = float(np.exp(beta_similarity))
    or_low = float(np.exp(beta_similarity - 1.96 * se_similarity))
    or_high = float(np.exp(beta_similarity + 1.96 * se_similarity))

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.fill_between(x_grid, ci_low, ci_high, color=COLORS["light_pink"], alpha=0.80, linewidth=0)
    ax.plot(x_grid, pred, color=COLORS["blue_green"], lw=1.45)
    zero_x = x[y == 0]
    nonzero_x = x[y == 1]
    ax.vlines(
        zero_x,
        ymin=0.00,
        ymax=0.035,
        color=COLORS["deep_purple"],
        alpha=0.45,
        linewidth=0.55,
        zorder=3,
    )
    ax.vlines(
        nonzero_x,
        ymin=0.965,
        ymax=1.00,
        color=COLORS["purple_pink"],
        alpha=0.62,
        linewidth=0.65,
        zorder=3,
    )

    label = (
        f"OR per 1 SD = {or_value:.2f}\n"
        f"95% CI {or_low:.2f}-{or_high:.2f}\n"
        f"{p_text(p_similarity)}\n"
        f"AUC = {float(fit['auc']):.3f}"
    )
    ax.text(
        0.04,
        0.96,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.8,
        color=COLORS["text"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", linewidth=0.5, alpha=0.95),
    )
    ax.set_xlabel("Inverse Euclidean similarity")
    ax.set_ylabel("Probability of nonzero confusion")
    ax.set_ylim(-0.04, 1.04)
    ax.grid(axis="both", color=COLORS["grid"], linewidth=0.45, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(OUTPUT_BASE.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUTPUT_BASE.with_suffix(".png"), bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)

    SUMMARY_TXT.write_text(
        "\n".join(
            [
                "Fig6 Logistic Probability Curve Refined",
                "",
                f"Data file: {PAIR_TABLE}",
                "Data source: real MobileNetV3 disease-pair table generated from existing experiment outputs.",
                f"Model: {MODEL}",
                f"X field: {X_FIELD}",
                f"Y field for occurrence: {Y_FIELD} > 0",
                f"Number of unordered disease pairs: {len(df)}",
                f"Zero-confusion pairs: {int((y == 0).sum())}",
                f"Nonzero-confusion pairs: {int((y == 1).sum())}",
                f"Minimum inverse Euclidean similarity: {x.min():.6f}",
                f"Maximum inverse Euclidean similarity: {x.max():.6f}",
                f"Standardized odds ratio: {or_value:.6f}",
                f"OR 95% CI lower: {or_low:.6f}",
                f"OR 95% CI upper: {or_high:.6f}",
                f"Similarity p-value: {p_similarity:.6g}",
                f"AUC: {float(fit['auc']):.6f}",
                f"Likelihood-ratio p-value: {float(fit['lr_p']):.6g}",
                f"McFadden pseudo-R2: {float(fit['pseudo_r2']):.6f}",
                "",
                "Plot note: bottom rug marks represent observed outcome 0; top rug marks represent observed outcome 1.",
                "",
                f"Output PDF: {OUTPUT_BASE.with_suffix('.pdf')}",
                f"Output PNG: {OUTPUT_BASE.with_suffix('.png')}",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    set_style()
    df = load_real_pair_data()
    fit = fit_logistic(df[X_FIELD].to_numpy(float), df["confusion_present"].to_numpy(int))
    draw_curve(df, fit)
    script_copy = SCRIPT_DIR / "Fig6_logistic_probability_curve_refined.py"
    script_copy.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Saved {OUTPUT_BASE.with_suffix('.pdf')}")
    print(f"Saved {OUTPUT_BASE.with_suffix('.png')}")
    print(SUMMARY_TXT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
