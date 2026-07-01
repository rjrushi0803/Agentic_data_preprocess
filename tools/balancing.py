"""
Dataset balancing utilities for classification tasks.

Functions:
  • balance_dataset — Apply SMOTE or random undersampling to handle class imbalance.
"""

import warnings
import polars as pl
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def balance_dataset(
    df: pl.DataFrame,
    target_col: str,
    method: str = "auto",
    random_state: int = 42,
) -> pl.DataFrame:
    """
    Balance a classification dataset using SMOTE or random undersampling.

    Strategy selection ('auto' mode):
      - If minority class has >= 6 samples AND total rows < 100k → SMOTE
      - Otherwise → RandomUnderSampler (faster, no synthetic data)

    Parameters
    ----------
    df : pl.DataFrame
        Input dataset.
    target_col : str
        Name of the target column (must be categorical/integer classification).
    method : str
        'auto', 'smote', or 'undersample'.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pl.DataFrame
        Balanced dataset.
    """
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    # Convert to pandas for sklearn compatibility
    pdf = df.to_pandas()

    # Separate features and target
    feature_cols = [c for c in pdf.columns if c != target_col]

    # Identify numeric features only (SMOTE needs numeric)
    numeric_features = pdf[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_features:
        print("  ⚠️  No numeric features found. Cannot apply SMOTE. Returning original data.")
        return df

    X = pdf[numeric_features].copy()
    y = pdf[target_col].copy()

    # Drop rows where target is NaN
    valid_mask = y.notna()
    X = X[valid_mask]
    y = y[valid_mask]

    # Fill NaN in features for SMOTE (it can't handle NaN)
    X = X.fillna(X.median())

    # Determine method
    min_class_count = y.value_counts().min()
    n_rows = len(X)

    if method == "auto":
        if min_class_count >= 6 and n_rows < 100_000:
            method = "smote"
        else:
            method = "undersample"

    print(f"  ℹ️  Balancing method: {method}")
    print(f"  ℹ️  Class distribution before: {dict(y.value_counts())}")

    if method == "smote":
        # SMOTE needs k_neighbors < min class count
        k = min(5, min_class_count - 1)
        if k < 1:
            print("  ⚠️  Too few minority samples for SMOTE. Using undersampling instead.")
            method = "undersample"
        else:
            sampler = SMOTE(k_neighbors=k, random_state=random_state)
            X_res, y_res = sampler.fit_resample(X, y)

    if method == "undersample":
        sampler = RandomUnderSampler(random_state=random_state)
        X_res, y_res = sampler.fit_resample(X, y)

    print(f"  ℹ️  Class distribution after: {dict(pd.Series(y_res).value_counts())}")

    # Rebuild the full DataFrame
    result_pdf = pd.DataFrame(X_res, columns=numeric_features)
    result_pdf[target_col] = y_res

    # Add back non-numeric feature columns (truncated/sampled to match length)
    # For SMOTE (oversampling), synthetic rows don't have categorical values,
    # so we only include rows up to original length for non-numeric cols
    non_numeric_features = [c for c in feature_cols if c not in numeric_features]
    if non_numeric_features:
        if len(result_pdf) <= len(pdf):
            # Undersampling: we can map back indices
            for col in non_numeric_features:
                result_pdf[col] = np.nan  # placeholder
            print(f"  ⚠️  Non-numeric columns ({non_numeric_features}) set to NaN for balanced rows.")
        else:
            # Oversampling: original rows keep their values, synthetic get NaN
            for col in non_numeric_features:
                original_vals = pdf[col][valid_mask].values
                padded = np.full(len(result_pdf), np.nan, dtype=object)
                padded[: len(original_vals)] = original_vals
                result_pdf[col] = padded
            print(f"  ⚠️  Non-numeric columns filled with NaN for synthetic rows.")

    return pl.from_pandas(result_pdf)
