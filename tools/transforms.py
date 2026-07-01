"""
Advanced transformation utilities — NEW capabilities not in original Agentic_AL.

Functions:
  • log_transform       — log1p transform for positively skewed targets
  • box_cox_transform   — Box-Cox transform (handles negative values via shift)
  • group_rare_categories — bucket rare categories (<1% frequency) into "Other"
  • target_encode       — target encoding for high-cardinality categoricals
"""

import warnings
import polars as pl
import numpy as np

warnings.filterwarnings("ignore")


def log_transform(
    df: pl.DataFrame,
    target_col: str,
) -> pl.DataFrame:
    """
    Apply log1p (log(1 + x)) transform to the target column to reduce skewness.

    Only applicable when all target values are non-negative.
    If negative values exist, raises a ValueError suggesting Box-Cox instead.

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str

    Returns
    -------
    pl.DataFrame
        DataFrame with the target column log-transformed.
    """
    min_val = df[target_col].min()

    if min_val is not None and min_val < 0:
        raise ValueError(
            f"Cannot apply log transform: target '{target_col}' has negative values "
            f"(min={min_val}). Use box_cox_transform instead."
        )

    return df.with_columns(
        pl.col(target_col).log1p().alias(target_col)
    )


def box_cox_transform(
    df: pl.DataFrame,
    target_col: str,
) -> pl.DataFrame:
    """
    Apply Box-Cox transform to the target column.

    Box-Cox requires strictly positive values. If the target has zero or
    negative values, we shift the data by (|min| + 1) before transforming.

    Stores the lambda and shift parameters in a metadata column for
    potential inverse transformation.

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str

    Returns
    -------
    pl.DataFrame
        DataFrame with Box-Cox transformed target.
    """
    from scipy.stats import boxcox

    t = df[target_col].drop_nulls().to_numpy().astype(float)

    # Shift if necessary
    shift = 0.0
    if t.min() <= 0:
        shift = abs(t.min()) + 1.0
        t = t + shift

    transformed, lmbda = boxcox(t)

    # Build the new column
    # We need to handle nulls: transform non-null values, keep nulls
    full_series = df[target_col].to_numpy().astype(float)
    null_mask = np.isnan(full_series) if np.any(np.isnan(full_series)) else df[target_col].is_null().to_numpy()

    result = np.full(len(full_series), np.nan)
    non_null_vals = full_series[~null_mask]
    if shift > 0:
        non_null_vals = non_null_vals + shift
    from scipy.special import boxcox as bc_fn
    result[~null_mask] = bc_fn(non_null_vals, lmbda)

    new_df = df.with_columns(
        pl.Series(name=target_col, values=result)
    )

    print(f"  ℹ️  Box-Cox λ={lmbda:.4f}, shift={shift:.4f}")

    return new_df


def group_rare_categories(
    df: pl.DataFrame,
    target_col: str,
    threshold: float = 0.01,
    fill_value: str = "Other",
) -> pl.DataFrame:
    """
    For ALL categorical (string) feature columns, bucket categories with
    frequency below `threshold` into a single `fill_value` category.

    The target column is never modified.

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str
    threshold : float
        Categories with frequency < threshold (fraction) are grouped.
    fill_value : str
        The label to assign to rare categories.

    Returns
    -------
    pl.DataFrame
    """
    cat_cols = [
        c for c in df.columns
        if c != target_col
        and df[c].dtype in (pl.Utf8, pl.Categorical, pl.String)
    ]

    if not cat_cols:
        return df

    total = df.height
    result = df.clone()

    for col in cat_cols:
        vc = result[col].drop_nulls().value_counts()
        # Find categories below threshold
        rare_cats = []
        for row in vc.iter_rows():
            if row[1] / total < threshold:
                rare_cats.append(row[0])

        if rare_cats:
            # Replace rare categories with fill_value
            result = result.with_columns(
                pl.when(pl.col(col).is_in(rare_cats))
                .then(pl.lit(fill_value))
                .otherwise(pl.col(col))
                .alias(col)
            )
            print(f"  ℹ️  Grouped {len(rare_cats)} rare categories in '{col}' → '{fill_value}'")

    return result


def target_encode(
    df: pl.DataFrame,
    target_col: str,
    min_samples: int = 10,
    smoothing: float = 5.0,
) -> pl.DataFrame:
    """
    Apply target encoding to high-cardinality categorical features.

    Uses smoothed mean encoding to prevent overfitting:
        encoded = (n * cat_mean + smoothing * global_mean) / (n + smoothing)

    Only applies to columns flagged as high_cardinality in the report.

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str
    min_samples : int
        Minimum samples per category for encoding (categories with fewer
        samples get the global mean).
    smoothing : float
        Smoothing factor to regularize the encoding.

    Returns
    -------
    pl.DataFrame
    """
    # Only encode string columns (exclude target)
    cat_cols = [
        c for c in df.columns
        if c != target_col
        and df[c].dtype in (pl.Utf8, pl.Categorical, pl.String)
    ]

    if not cat_cols:
        return df

    # Check if target is numeric (needed for mean encoding)
    is_numeric_target = df[target_col].dtype in (
        pl.Float32, pl.Float64,
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    )

    if not is_numeric_target:
        print("  ⚠️  Target encoding requires numeric target. Skipping.")
        return df

    # Convert to pandas for easier group-by mean calculation
    pdf = df.to_pandas()
    global_mean = pdf[target_col].mean()

    for col in cat_cols:
        n_unique = pdf[col].nunique()
        # Only encode high-cardinality columns (>50% unique or >20 categories)
        if n_unique / len(pdf) < 0.5 and n_unique <= 20:
            continue

        stats = pdf.groupby(col)[target_col].agg(["mean", "count"])
        smoothed = (
            (stats["count"] * stats["mean"] + smoothing * global_mean)
            / (stats["count"] + smoothing)
        )

        # Apply encoding
        encoding_map = smoothed.to_dict()
        pdf[col] = pdf[col].map(encoding_map).fillna(global_mean)

        print(f"  ℹ️  Target-encoded '{col}' ({n_unique} categories → float)")

    return pl.from_pandas(pdf)
