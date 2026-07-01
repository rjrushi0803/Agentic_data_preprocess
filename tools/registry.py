"""
Tool Registry — wraps all preprocessing functions as LangChain tools.

All tools mutate the shared `data_store` dictionary instead of returning
DataFrames directly (this avoids serializing huge DataFrames through the
LLM context window).

Tools exposed to the LLM:
  ┌──────────────────────────────┬───────────────────────────────────────┐
  │ Tool                         │ Purpose                               │
  ├──────────────────────────────┼───────────────────────────────────────┤
  │ initial_data_report_tool     │ Generate initial data quality report  │
  │ final_data_report_tool       │ Generate final data quality report    │
  │ plotting_tool                │ Generate EDA plots                    │
  │ remove_duplicates_tool       │ Remove duplicate rows                 │
  │ simple_impute_tool           │ Median/mode imputation (target col)   │
  │ knn_impute_tool              │ KNN imputation (all numeric features) │
  │ drop_nan_tool                │ Drop rows with NaN target             │
  │ fix_outliers_tool            │ Remove IQR outliers on target         │
  │ log_transform_tool           │ Log1p transform on target             │
  │ box_cox_transform_tool       │ Box-Cox transform on target           │
  │ group_rare_categories_tool   │ Bucket rare categories into "Other"   │
  │ balance_dataset_tool         │ SMOTE / undersampling for imbalance   │
  └──────────────────────────────┴───────────────────────────────────────┘
"""

import polars as pl
from langchain.tools import tool

from tools.report import data_quality_report
from tools.cleaning import (
    remove_duplicates,
    simple_impute,
    knn_impute,
    drop_nan,
    fix_outliers_iqr,
)
from tools.transforms import (
    log_transform,
    box_cox_transform,
    group_rare_categories,
)
from tools.balancing import balance_dataset
from tools.plotting import automated_target_eda


def make_tools(df: pl.DataFrame, data_store: dict) -> list:
    """
    Create and return all LangChain tool objects.

    The tools capture `data_store` via closure and mutate it in-place.
    The graph reads from `data_store` after the agent finishes.

    Parameters
    ----------
    df : pl.DataFrame
        The input dataset.
    data_store : dict
        Shared mutable state with keys:
          'df', 'raw_df', 'initial_report', 'final_report'

    Returns
    -------
    list
        List of LangChain @tool decorated functions.
    """
    data_store["df"] = df.clone()
    data_store["raw_df"] = df.clone()

    # ── REPORTING TOOLS ──────────────────────────────────────

    @tool
    def initial_data_report_tool(target_column: str) -> str:
        """
        Generates and returns the INITIAL data quality report.
        Call this FIRST before any preprocessing.

        Args:
            target_column (str): Name of the target column.
        """
        data_store["initial_report"] = data_quality_report(
            data_store["df"], target_column
        )
        return str(data_store["initial_report"])

    @tool
    def final_data_report_tool(target_column: str) -> str:
        """
        Generates and returns the FINAL data quality report AFTER cleaning.
        Call this after all preprocessing steps are done.

        Args:
            target_column (str): Name of the target column.
        """
        data_store["final_report"] = data_quality_report(
            data_store["df"], target_column
        )
        return str(data_store["final_report"])

    @tool
    def plotting_tool(target_column: str, output_dir: str) -> str:
        """
        Generates and saves publication-ready EDA plots to the output directory.

        Args:
            target_column (str): Name of the target column.
            output_dir (str): Directory path to save the plots.
        """
        automated_target_eda(data_store["df"], target_column, output_dir)
        return f"EDA plots generated and saved to '{output_dir}'."

    # ── CLEANING TOOLS ───────────────────────────────────────

    @tool
    def remove_duplicates_tool(target_column: str) -> str:
        """
        Removes duplicate rows from the dataset.
        Duplicates are checked on ALL columns EXCEPT the target column.

        Args:
            target_column (str): Name of the target column.
        """
        before = data_store["df"].height
        data_store["df"] = remove_duplicates(data_store["df"], target_column)
        after = data_store["df"].height
        return f"Removed {before - after} duplicate rows. Shape: {data_store['df'].shape}"

    @tool
    def simple_impute_tool(target_column: str) -> str:
        """
        Imputes missing values in the target column using median (numeric) or mode (categorical).

        Args:
            target_column (str): Name of the target column to impute.
        """
        before_nulls = data_store["df"][target_column].null_count()
        data_store["df"] = simple_impute(data_store["df"], target_column)
        after_nulls = data_store["df"][target_column].null_count()
        return (
            f"Imputed {before_nulls - after_nulls} missing values in '{target_column}'. "
            f"Shape: {data_store['df'].shape}"
        )

    @tool
    def knn_impute_tool(target_column: str) -> str:
        """
        Applies KNN-based imputation to all numeric feature columns (NOT the target).
        More accurate than simple imputation because it uses feature relationships.
        Use this for moderate missing data (5-30%).

        Args:
            target_column (str): Name of the target column (excluded from imputation).
        """
        data_store["df"] = knn_impute(data_store["df"], target_column)
        return f"KNN imputation complete for numeric features. Shape: {data_store['df'].shape}"

    @tool
    def drop_nan_tool(target_column: str) -> str:
        """
        Drops rows where the target column has missing/NaN values.
        Use when missing_pct > 30%.

        Args:
            target_column (str): Name of the target column.
        """
        before = data_store["df"].height
        data_store["df"] = drop_nan(data_store["df"], target_column)
        after = data_store["df"].height
        return f"Dropped {before - after} rows with NaN in '{target_column}'. Shape: {data_store['df'].shape}"

    @tool
    def fix_outliers_tool(target_column: str) -> str:
        """
        Removes rows where the target value is outside the IQR boundary.
        Boundary: Q1 - 1.5*IQR <= value <= Q3 + 1.5*IQR

        Args:
            target_column (str): Name of the target column.
        """
        before = data_store["df"].height
        data_store["df"] = fix_outliers_iqr(data_store["df"], target_column)
        after = data_store["df"].height
        return (
            f"Removed {before - after} outlier rows from '{target_column}'. "
            f"Shape: {data_store['df'].shape}"
        )

    # ── TRANSFORM TOOLS ──────────────────────────────────────

    @tool
    def log_transform_tool(target_column: str) -> str:
        """
        Applies log1p (log(1+x)) transform to reduce skewness in the target column.
        Only works when all target values are non-negative.
        If negative values exist, use box_cox_transform_tool instead.

        Args:
            target_column (str): Name of the target column.
        """
        try:
            data_store["df"] = log_transform(data_store["df"], target_column)
            return f"Log1p transform applied to '{target_column}'. Shape: {data_store['df'].shape}"
        except ValueError as e:
            return f"ERROR: {e}"

    @tool
    def box_cox_transform_tool(target_column: str) -> str:
        """
        Applies Box-Cox transform to reduce skewness in the target column.
        Handles negative values by auto-shifting the data.
        Use when log transform is not suitable (negative values).

        Args:
            target_column (str): Name of the target column.
        """
        data_store["df"] = box_cox_transform(data_store["df"], target_column)
        return f"Box-Cox transform applied to '{target_column}'. Shape: {data_store['df'].shape}"

    @tool
    def group_rare_categories_tool(target_column: str) -> str:
        """
        Groups rare categories (< 1% frequency) into 'Other' for ALL
        categorical feature columns. The target column is never modified.

        Args:
            target_column (str): Name of the target column (excluded from grouping).
        """
        data_store["df"] = group_rare_categories(data_store["df"], target_column)
        return f"Rare categories grouped into 'Other'. Shape: {data_store['df'].shape}"

    # ── BALANCING TOOLS ──────────────────────────────────────

    @tool
    def balance_dataset_tool(target_column: str) -> str:
        """
        Balances a classification dataset using SMOTE (oversampling) or
        random undersampling. Automatically selects the best method.
        Only use for classification tasks with imbalance_ratio > 3.

        Args:
            target_column (str): Name of the target column.
        """
        before = data_store["df"].height
        data_store["df"] = balance_dataset(data_store["df"], target_column)
        after = data_store["df"].height
        return (
            f"Dataset balanced. Rows: {before} → {after}. "
            f"Shape: {data_store['df'].shape}"
        )

    # ── RETURN ALL TOOLS ─────────────────────────────────────
    return [
        # Reporting
        initial_data_report_tool,
        final_data_report_tool,
        plotting_tool,
        # Cleaning
        remove_duplicates_tool,
        simple_impute_tool,
        knn_impute_tool,
        drop_nan_tool,
        fix_outliers_tool,
        # Transforms
        log_transform_tool,
        box_cox_transform_tool,
        group_rare_categories_tool,
        # Balancing
        balance_dataset_tool,
    ]
