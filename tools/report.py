"""
Polars-accelerated Data Quality Report Generator.

Generates a compact, actionable, LLM-friendly JSON report focused
on preprocessing decisions relevant for ML training.

Uses Polars for fast statistical computation, falling back to
scipy for skewness/kurtosis calculations.
"""

import warnings
import json
import polars as pl
import numpy as np
from scipy.stats import skew, kurtosis

warnings.filterwarnings("ignore")


def data_quality_report(
    df: pl.DataFrame,
    target_col: str,
    sample_size: int = 50_000,
) -> dict:
    """
    Industry-grade ML preprocessing report.

    Parameters
    ----------
    df : pl.DataFrame
        Input dataset.
    target_col : str
        Name of the target column.
    sample_size : int
        Max rows to sample for expensive computations.

    Returns
    -------
    dict
        Structured report with sections:
          dataset_info, duplicate_analysis, target_analysis,
          feature_issues, correlation_analysis,
          recommended_preprocessing_pipeline, ml_readiness.
    """
    report = {}
    n_rows = df.height
    n_cols = df.width

    # Subsample for expensive ops
    df_s = df.sample(min(sample_size, n_rows), seed=42) if n_rows > sample_size else df

    # Column type classification
    num_cols = [
        c for c in df.columns
        if df[c].dtype in (
            pl.Float32, pl.Float64,
            pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        )
    ]
    cat_cols = [c for c in df.columns if df[c].dtype in (pl.Utf8, pl.Categorical, pl.String)]
    feature_num = [c for c in num_cols if c != target_col]
    feature_cat = [c for c in cat_cols if c != target_col]

    # ══════════════════════════════════════════════════════════
    # 1. DATASET INFO
    # ══════════════════════════════════════════════════════════
    is_numeric_target = target_col in num_cols
    task_type = "regression" if is_numeric_target else "classification"

    report["dataset_info"] = {
        "rows": n_rows,
        "columns": n_cols,
        "target_column": target_col,
        "task_type": task_type,
        "numeric_features": len(feature_num),
        "categorical_features": len(feature_cat),
        "memory_mb": round(df.estimated_size("mb"), 3),
    }

    # ══════════════════════════════════════════════════════════
    # 2. DUPLICATE ANALYSIS
    # ══════════════════════════════════════════════════════════
    # Check duplicates excluding target column
    dup_check_cols = [c for c in df.columns if c != target_col]
    df_dup = df.select(dup_check_cols)
    dup_count = n_rows - df_dup.unique().height

    dup_pct = round((dup_count / n_rows) * 100, 2) if n_rows > 0 else 0.0

    dup_issues = []
    dup_actions = []
    if dup_count > 0:
        dup_issues.append("duplicate_rows")
        dup_actions.append("remove_duplicates")

    report["duplicate_analysis"] = {
        "duplicate_count": dup_count,
        "duplicate_pct": dup_pct,
        "issues": dup_issues,
        "recommended_actions": dup_actions,
    }

    # ══════════════════════════════════════════════════════════
    # 3. TARGET ANALYSIS
    # ══════════════════════════════════════════════════════════
    target_issues = []
    target_actions = []

    target_series = df[target_col]
    target_null_count = target_series.null_count()
    target_missing_pct = round((target_null_count / n_rows) * 100, 2) if n_rows > 0 else 0.0

    target_info = {
        "missing_count": target_null_count,
        "missing_pct": target_missing_pct,
        "issues": [],
        "recommended_actions": [],
    }

    if task_type == "regression":
        t = target_series.drop_nulls().to_numpy().astype(float)

        if len(t) > 3:
            target_skew = round(float(skew(t)), 4)
            q1 = float(np.percentile(t, 25))
            q3 = float(np.percentile(t, 75))
            iqr = q3 - q1
            outlier_mask = (t < q1 - 1.5 * iqr) | (t > q3 + 1.5 * iqr)
            outlier_pct = round(float(outlier_mask.mean()) * 100, 2)

            target_info.update({
                "mean": round(float(t.mean()), 4),
                "std": round(float(t.std()), 4),
                "min": round(float(t.min()), 4),
                "max": round(float(t.max()), 4),
                "median": round(float(np.median(t)), 4),
                "skewness": target_skew,
                "outlier_pct": outlier_pct,
                "has_negative_values": bool(t.min() < 0),
            })

            if abs(target_skew) > 1:
                target_issues.append("high_target_skew")
                if t.min() > 0:
                    target_actions.append("consider_log_transform_target")
                else:
                    target_actions.append("consider_box_cox_transform_target")

            if outlier_pct > 5:
                target_issues.append("target_outliers")
                target_actions.append("review_target_outliers")

    else:  # classification
        # Convert to pandas just for value_counts (Polars has it too)
        vc = target_series.drop_nulls().value_counts()
        total_non_null = target_series.drop_nulls().len()

        # Extract class distribution
        class_dist = {}
        for row in vc.iter_rows():
            class_dist[str(row[0])] = round(row[1] / total_non_null, 4)

        counts = [row[1] for row in vc.iter_rows()]
        majority_pct = round(max(counts) / total_non_null * 100, 2)
        minority_count = min(counts)
        imbalance_ratio = round(max(counts) / minority_count, 2) if minority_count > 0 else 999.0

        target_info.update({
            "class_distribution": class_dist,
            "n_classes": len(class_dist),
            "majority_class_pct": majority_pct,
            "imbalance_ratio": imbalance_ratio,
        })

        if imbalance_ratio > 3:
            target_issues.append("class_imbalance")
            target_actions.append("use_balanced_sampling")

    if target_missing_pct > 0:
        target_issues.append("missing_target_values")
        if target_missing_pct > 30:
            target_actions.append("drop_missing_target_rows")
        else:
            target_actions.append("impute_missing_target")

    target_info["issues"] = target_issues
    target_info["recommended_actions"] = target_actions
    report["target_analysis"] = target_info

    # ══════════════════════════════════════════════════════════
    # 4. FEATURE ISSUES
    # ══════════════════════════════════════════════════════════
    feature_issues = {}

    # ── Numeric features ──
    for col in feature_num:
        issues = []
        actions = []
        s = df_s[col]

        # Missing values
        missing_pct = round((s.null_count() / s.len()) * 100, 2) if s.len() > 0 else 0.0
        if missing_pct > 0:
            issues.append("missing_values")
            if missing_pct > 40:
                actions.append("consider_drop_column")
            elif missing_pct > 5:
                actions.append("knn_imputation")
            else:
                actions.append("median_imputation")

        # Skewness
        s_clean = s.drop_nulls().to_numpy().astype(float)
        if len(s_clean) > 10:
            col_skew = float(skew(s_clean))
            if abs(col_skew) > 1:
                issues.append("high_skew")
                actions.append("consider_log_transform")

        # Outliers
        if len(s_clean) > 10:
            q1 = float(np.percentile(s_clean, 25))
            q3 = float(np.percentile(s_clean, 75))
            iqr = q3 - q1
            out_mask = (s_clean < q1 - 1.5 * iqr) | (s_clean > q3 + 1.5 * iqr)
            outlier_pct_feat = float(out_mask.mean()) * 100
            if outlier_pct_feat > 5:
                issues.append("high_outliers")
                actions.append("review_outliers")

        # Constant
        if s.n_unique() <= 1:
            issues.append("constant_feature")
            actions.append("remove_feature")

        if issues:
            feature_issues[col] = {
                "feature_type": "numeric",
                "missing_pct": missing_pct,
                "issues": list(set(issues)),
                "recommended_actions": list(set(actions)),
            }

    # ── Categorical features ──
    for col in feature_cat:
        issues = []
        actions = []
        s = df[col]

        # Missing
        missing_pct = round((s.null_count() / s.len()) * 100, 2) if s.len() > 0 else 0.0
        if missing_pct > 0:
            issues.append("missing_values")
            actions.append("mode_imputation")

        # High cardinality
        n_unique = s.n_unique()
        cardinality_pct = (n_unique / n_rows) * 100 if n_rows > 0 else 0.0
        if cardinality_pct > 50:
            issues.append("high_cardinality")
            actions.append("consider_target_encoding")

        # Rare categories
        vc = s.drop_nulls().value_counts()
        total = s.drop_nulls().len()
        if total > 0:
            rare_count = sum(1 for row in vc.iter_rows() if row[1] / total < 0.01)
            if rare_count > 0:
                issues.append("rare_categories")
                actions.append("group_rare_categories")

        # Constant
        if n_unique <= 1:
            issues.append("constant_feature")
            actions.append("remove_feature")

        if issues:
            feature_issues[col] = {
                "feature_type": "categorical",
                "missing_pct": missing_pct,
                "n_unique": n_unique,
                "issues": list(set(issues)),
                "recommended_actions": list(set(actions)),
            }

    report["feature_issues"] = feature_issues

    # ══════════════════════════════════════════════════════════
    # 5. CORRELATION / LEAKAGE ANALYSIS
    # ══════════════════════════════════════════════════════════
    correlation_info = {
        "high_correlation_pairs": [],
        "potential_leakage_features": [],
    }

    if task_type == "regression" and len(num_cols) > 1:
        # Use pandas for correlation matrix (Polars corr is column-wise)
        corr_df = df.select(num_cols).to_pandas()
        corr_matrix = corr_df.corr()

        # Feature-feature high correlation
        for i in range(len(feature_num)):
            for j in range(i + 1, len(feature_num)):
                c1, c2 = feature_num[i], feature_num[j]
                if c1 in corr_matrix.columns and c2 in corr_matrix.columns:
                    val = abs(float(corr_matrix.loc[c1, c2]))
                    if val > 0.9:
                        correlation_info["high_correlation_pairs"].append({
                            "feature_1": c1,
                            "feature_2": c2,
                            "correlation": round(val, 3),
                        })

        # Leakage detection
        if target_col in corr_matrix.columns:
            target_corr = corr_matrix[target_col]
            leakage = [
                c for c in target_corr.index
                if c != target_col and abs(float(target_corr[c])) > 0.95
            ]
            correlation_info["potential_leakage_features"] = leakage

    report["correlation_analysis"] = correlation_info

    # ══════════════════════════════════════════════════════════
    # 6. RECOMMENDED PREPROCESSING PIPELINE
    # ══════════════════════════════════════════════════════════
    pipeline = set()

    for feat_info in feature_issues.values():
        for action in feat_info["recommended_actions"]:
            pipeline.add(action)

    for action in target_actions:
        pipeline.add(action)

    for action in dup_actions:
        pipeline.add(action)

    if correlation_info["high_correlation_pairs"]:
        pipeline.add("remove_multicollinearity")
    if correlation_info["potential_leakage_features"]:
        pipeline.add("remove_leakage_features")

    report["recommended_preprocessing_pipeline"] = sorted(list(pipeline))

    # ══════════════════════════════════════════════════════════
    # 7. ML READINESS SCORE
    # ══════════════════════════════════════════════════════════
    total_issue_count = (
        len(feature_issues)
        + len(target_issues)
        + len(dup_issues)
        + len(correlation_info["high_correlation_pairs"])
        + len(correlation_info["potential_leakage_features"])
    )

    score = max(0, round(100 - total_issue_count * 3, 2))

    if score >= 85:
        status = "READY"
    elif score >= 65:
        status = "NEEDS_MINOR_PREPROCESSING"
    elif score >= 40:
        status = "NEEDS_SIGNIFICANT_PREPROCESSING"
    else:
        status = "NOT_READY"

    report["ml_readiness"] = {
        "score": score,
        "status": status,
        "total_issue_count": total_issue_count,
    }

    return report


def save_report_json(
    report_dict: dict,
    save_path: str,
    indent: int = 4,
) -> None:
    """Save a report dictionary to a JSON file."""
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=indent, ensure_ascii=False)
    print(f"✅ Report saved → {save_path}")
