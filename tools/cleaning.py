"""
Core data cleaning utilities.

All functions operate on Polars DataFrames and return Polars DataFrames.
These are the backend implementations; tool wrappers call these functions.

Functions:
  • remove_duplicates   — drop duplicate rows (excluding target column)
  • simple_impute       — median/mode imputation for target column
  • knn_impute          — KNN-based imputation for all numeric features
  • drop_nan            — drop rows with NaN in target column
  • fix_outliers_iqr    — drop rows outside IQR boundary on target column
"""

import warnings
import polars as pl
import numpy as np

warnings.filterwarnings("ignore")


def remove_duplicates(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """
    Remove duplicate rows based on all columns EXCEPT the target column.

    Rationale: Two molecules might have identical features but different
    experimental bioactivity values. We consider them duplicates only if
    all non-target columns match.

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str

    Returns
    -------
    pl.DataFrame
        Deduplicated dataset.
    """
    dup_check_cols = [c for c in df.columns if c != target_col]
    return df.unique(subset=dup_check_cols, maintain_order=True)


def simple_impute(
    df: pl.DataFrame,
    target_col: str,
    strategy: str = "auto",
) -> pl.DataFrame:
    """
    Impute missing values in the target column.

    Strategy:
      - 'auto'   → median for numeric, mode for categorical
      - 'mean'   → mean for numeric, mode for categorical
      - 'median' → median for numeric

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str
    strategy : str

    Returns
    -------
    pl.DataFrame
    """
    col_dtype = df[target_col].dtype
    is_numeric = col_dtype in (
        pl.Float32, pl.Float64,
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
    )

    if is_numeric:
        if strategy == "mean":
            fill_val = df[target_col].mean()
        else:
            fill_val = df[target_col].median()
        return df.with_columns(pl.col(target_col).fill_null(fill_val))
    else:
        # Mode: most frequent value
        mode_val = (
            df[target_col]
            .drop_nulls()
            .value_counts()
            .sort("count", descending=True)
            .row(0)[0]
        )
        return df.with_columns(pl.col(target_col).fill_null(pl.lit(mode_val)))


def knn_impute(
    df: pl.DataFrame,
    target_col: str,
    n_neighbors: int = 5,
) -> pl.DataFrame:
    """
    KNN-based imputation for all numeric feature columns.
    Uses scikit-learn's KNNImputer under the hood.

    This is more accurate than simple median imputation because it
    considers feature relationships (e.g., molecular weight correlates
    with LogP).

    The target column is excluded from imputation to prevent data leakage.

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str
    n_neighbors : int

    Returns
    -------
    pl.DataFrame
    """
    from sklearn.impute import KNNImputer

    # Identify numeric columns to impute (exclude target)
    num_cols = [
        c for c in df.columns
        if c != target_col
        and df[c].dtype in (
            pl.Float32, pl.Float64,
            pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        )
    ]

    if not num_cols:
        return df  # nothing to impute

    # Check if any numeric cols actually have nulls
    cols_with_nulls = [c for c in num_cols if df[c].null_count() > 0]
    if not cols_with_nulls:
        return df

    # Convert to pandas for sklearn
    pdf = df.to_pandas()

    imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")
    pdf[num_cols] = imputer.fit_transform(pdf[num_cols])

    return pl.from_pandas(pdf)


def drop_nan(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """
    Drop rows where the target column is null/NaN.

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str

    Returns
    -------
    pl.DataFrame
    """
    return df.filter(pl.col(target_col).is_not_null())


def fix_outliers_iqr(
    df: pl.DataFrame,
    target_col: str,
    factor: float = 1.5,
) -> pl.DataFrame:
    """
    Remove rows where the target value falls outside the IQR boundary.

    Boundary: Q1 - factor*IQR <= value <= Q3 + factor*IQR

    Parameters
    ----------
    df : pl.DataFrame
    target_col : str
    factor : float
        IQR multiplier (default 1.5 = standard Tukey fence).

    Returns
    -------
    pl.DataFrame
    """
    t = df[target_col].drop_nulls().to_numpy().astype(float)

    q1 = float(np.percentile(t, 25))
    q3 = float(np.percentile(t, 75))
    iqr = q3 - q1
    lo = q1 - factor * iqr
    hi = q3 + factor * iqr

    return df.filter(
        (pl.col(target_col) >= lo) & (pl.col(target_col) <= hi)
    )
