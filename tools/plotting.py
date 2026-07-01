"""
Publication-ready EDA plotting module.

Generates target-aware plots and saves them to the project output directory.
Automatically detects whether the task is regression or classification.

Plots generated:
  Regression:
    • Target distribution (histogram + KDE)
    • Violin + Box combined plot (outlier visualization)
    • QQ plot (normality check)

  Classification:
    • Class distribution (horizontal bar)
    • Class proportion (donut plot)

All plots use a consistent publication style with high DPI.
"""

import os
import warnings

import numpy as np
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# GLOBAL STYLE (Publication Ready)
# ═══════════════════════════════════════════════════════════════
plt.style.use("seaborn-v0_8-whitegrid")

sns.set_context("talk", font_scale=1.0)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 400,
    "axes.titlesize": 20,
    "axes.labelsize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ═══════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════
def _save_plot(output_dir: str, filename: str) -> None:
    """Save current figure and close."""
    path = os.path.join(output_dir, filename)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", facecolor="white", dpi=400)
    plt.close()
    print(f"  📊 Saved → {path}")


def _detect_target_type(series: pl.Series, cat_threshold: int = 20) -> str:
    """Detect whether the target is numerical or categorical."""
    dtype = series.dtype

    if dtype in (pl.Utf8, pl.Categorical, pl.String):
        return "categorical"

    if dtype == pl.Boolean:
        return "categorical"

    if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
        if series.n_unique() <= cat_threshold:
            return "categorical"

    return "numerical"


# ═══════════════════════════════════════════════════════════════
# CATEGORICAL TARGET EDA
# ═══════════════════════════════════════════════════════════════
def _categorical_target_eda(
    df: pl.DataFrame,
    target_col: str,
    output_dir: str,
) -> None:
    """Generate plots for categorical target columns."""

    target = df[target_col].drop_nulls()
    vc = target.value_counts().sort("count", descending=True)

    labels = [str(row[0]) for row in vc.iter_rows()]
    counts = [row[1] for row in vc.iter_rows()]
    total = sum(counts)
    pcts = [c / total * 100 for c in counts]

    # ── Horizontal Bar Plot ──
    fig, ax = plt.subplots(figsize=(10, max(6, len(labels) * 0.5)))
    bars = ax.barh(range(len(labels)), counts, color=sns.color_palette("viridis", len(labels)))

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)

    for i, (count, pct) in enumerate(zip(counts, pcts)):
        ax.text(count, i, f"  {count} ({pct:.1f}%)", va="center", fontsize=12, fontweight="bold")

    ax.set_title(f"Target Class Distribution\n{target_col}", pad=20)
    ax.set_xlabel("Count")
    ax.set_ylabel("Classes")
    _save_plot(output_dir, "categorical_target_distribution.png")

    # ── Donut Plot ──
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.82,
        wedgeprops=dict(width=0.35),
        colors=sns.color_palette("viridis", len(labels)),
    )
    plt.setp(autotexts, size=11, weight="bold")
    ax.set_title(f"Target Distribution Donut\n{target_col}", pad=25)

    centre = plt.Circle((0, 0), 0.55, fc="white")
    fig.gca().add_artist(centre)
    _save_plot(output_dir, "categorical_target_donut.png")


# ═══════════════════════════════════════════════════════════════
# NUMERICAL TARGET EDA
# ═══════════════════════════════════════════════════════════════
def _numerical_target_eda(
    df: pl.DataFrame,
    target_col: str,
    output_dir: str,
) -> None:
    """Generate plots for numerical (regression) target columns."""

    target = df[target_col].drop_nulls().to_numpy().astype(float)

    # ── Distribution Plot ──
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(target, kde=True, bins=40, color="royalblue", edgecolor="black", linewidth=0.5, ax=ax)
    ax.set_title(f"Target Distribution\n{target_col}", pad=20)
    ax.set_xlabel(target_col)
    ax.set_ylabel("Frequency")

    # Add stats annotation
    stats_text = f"μ={np.mean(target):.3f}\nσ={np.std(target):.3f}\nskew={float(stats.skew(target)):.3f}"
    ax.text(
        0.97, 0.95, stats_text,
        transform=ax.transAxes, fontsize=11,
        va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.6),
    )
    _save_plot(output_dir, "numerical_distribution.png")

    # ── Violin + Box Combined ──
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.violinplot(y=target, inner=None, color="skyblue", linewidth=1.5, ax=ax)
    sns.boxplot(y=target, width=0.15, color="white", linewidth=1.5, fliersize=3, ax=ax)
    ax.set_title(f"Distribution Shape & Outliers\n{target_col}", pad=20)
    ax.set_ylabel(target_col)
    _save_plot(output_dir, "numerical_violin_box.png")

    # ── QQ Plot ──
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    stats.probplot(target, dist="norm", plot=ax)
    ax.set_title(f"QQ Plot (Normality Check)\n{target_col}", pad=20)
    _save_plot(output_dir, "numerical_qq_plot.png")

    # ── Before/After Comparison (if data was cleaned) ──
    # This is saved separately and is useful for the reviewer
    fig, ax = plt.subplots(figsize=(10, 4))
    q1 = np.percentile(target, 25)
    q3 = np.percentile(target, 75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = target[(target < lo) | (target > hi)]
    inliers = target[(target >= lo) & (target <= hi)]

    ax.hist(inliers, bins=30, color="steelblue", alpha=0.8, label=f"Inliers ({len(inliers)})", edgecolor="black")
    if len(outliers) > 0:
        ax.hist(outliers, bins=15, color="tomato", alpha=0.6, label=f"Outliers ({len(outliers)})", edgecolor="black")
    ax.axvline(lo, color="red", linestyle="--", alpha=0.7, label=f"IQR bounds [{lo:.2f}, {hi:.2f}]")
    ax.axvline(hi, color="red", linestyle="--", alpha=0.7)
    ax.set_title(f"Outlier Analysis\n{target_col}", pad=20)
    ax.legend(fontsize=10)
    _save_plot(output_dir, "numerical_outlier_analysis.png")


# ═══════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════
def automated_target_eda(
    df: pl.DataFrame,
    target_col: str,
    output_dir: str = "target_eda",
) -> None:
    """
    Run automated EDA on the target column and save plots.

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str
    output_dir : str
        Directory to save plot images.
    """
    os.makedirs(output_dir, exist_ok=True)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe. Available: {df.columns}")

    target_type = _detect_target_type(df[target_col])
    print(f"  ℹ️  Detected target type: {target_type}")

    if target_type == "categorical":
        _categorical_target_eda(df, target_col, output_dir)
    else:
        _numerical_target_eda(df, target_col, output_dir)

    print(f"  ✅ EDA complete → {output_dir}/")
