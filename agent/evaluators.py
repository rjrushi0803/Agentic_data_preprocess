"""
LangSmith evaluators for the Agentic Preprocessor.

These evaluators score the agent's output on multiple dimensions:
  1. Mandatory step completion
  2. Tool selection quality
  3. Execution efficiency
  4. Report quality
  5. Data integrity (new — checks row loss ratio)
"""

from langsmith import EvaluationResult
from langsmith.schemas import Run
from typing import Optional


# ══════════════════════════════════════════════════════════════
# EVALUATOR 1: Mandatory Steps Completion
# ══════════════════════════════════════════════════════════════
def evaluate_mandatory_steps(run: Run, example_output=None) -> EvaluationResult:
    """
    Check if the agent completed all 5 mandatory workflow steps.

    Steps:
      1. initial_data_report_tool called
      2. Analysis of the report (evidence of reasoning)
      3. At least one cleaning tool called
      4. final_data_report_tool called (MANDATORY)
      5. plotting_tool called + final summary provided
    """
    output = run.outputs or {}
    messages = str(output)

    step_checks = {
        "initial_report": "initial_data_report_tool" in messages,
        "analysis": (
            "initial" in messages.lower()
            and ("issue" in messages.lower() or "report" in messages.lower())
        ),
        "cleaning": any(
            tool in messages
            for tool in [
                "remove_duplicates_tool",
                "simple_impute_tool",
                "drop_nan_tool",
                "fix_outliers_tool",
                "log_transform_tool",
                "box_cox_transform_tool",
                "knn_impute_tool",
                "balance_dataset_tool",
                "group_rare_categories_tool",
            ]
        ),
        "final_report": "final_data_report_tool" in messages,
        "summary": any(
            kw in messages for kw in ["Final Summary", "Actions Taken", "plotting_tool"]
        ),
    }

    completed = sum(step_checks.values())
    score = completed / 5.0

    details = []
    for step, passed in step_checks.items():
        icon = "✓" if passed else "✗"
        details.append(f"{icon} {step}")

    return EvaluationResult(
        key="mandatory_steps_completed",
        score=score,
        comment=f"{completed}/5 steps completed. {'; '.join(details)}",
    )


# ══════════════════════════════════════════════════════════════
# EVALUATOR 2: Tool Selection Quality
# ══════════════════════════════════════════════════════════════
def evaluate_tool_selection(run: Run, example_output=None) -> EvaluationResult:
    """
    Score the quality and appropriateness of tool selection.
    Higher score for more tools used with reasoning provided.
    """
    output = run.outputs or {}
    messages = str(output)

    all_tools = [
        "remove_duplicates_tool",
        "simple_impute_tool",
        "drop_nan_tool",
        "fix_outliers_tool",
        "log_transform_tool",
        "box_cox_transform_tool",
        "knn_impute_tool",
        "balance_dataset_tool",
        "group_rare_categories_tool",
    ]

    tools_called = {t: messages.count(t) for t in all_tools if t in messages}
    total_calls = sum(tools_called.values())

    has_reasoning = any(
        kw in messages.lower() for kw in ["reason", "because", "justified", "report shows"]
    )

    if total_calls == 0:
        score = 0.0
    else:
        base_score = min(total_calls / 5.0, 0.9)
        reasoning_bonus = 0.1 if has_reasoning else 0.0
        score = min(base_score + reasoning_bonus, 1.0)

    return EvaluationResult(
        key="tool_selection_quality",
        score=score,
        comment=f"Tools used: {list(tools_called.keys())}. Reasoning: {has_reasoning}.",
    )


# ══════════════════════════════════════════════════════════════
# EVALUATOR 3: Execution Efficiency
# ══════════════════════════════════════════════════════════════
def evaluate_efficiency(run: Run, example_output=None) -> EvaluationResult:
    """
    Flag if the agent took more than 5 minutes (300s).
    """
    total_time = 0.0
    if run.end_time and run.start_time:
        total_time = (run.end_time - run.start_time).total_seconds()

    is_efficient = total_time < 300

    return EvaluationResult(
        key="execution_efficiency",
        score=1.0 if is_efficient else 0.5,
        comment=f"Completed in {total_time:.2f}s. {'Efficient' if is_efficient else 'Slow — exceeded 5min limit'}.",
    )


# ══════════════════════════════════════════════════════════════
# EVALUATOR 4: Report Quality
# ══════════════════════════════════════════════════════════════
def evaluate_report_quality(run: Run, example_output=None) -> EvaluationResult:
    """
    Verify that the final report contains required sections.
    """
    output = run.outputs or {}
    final_report = output.get("final_report", {})
    report_str = str(final_report)

    required_sections = [
        "dataset_info",
        "target_analysis",
        "feature_issues",
        "ml_readiness",
        "duplicate_analysis",
    ]
    found = [s for s in required_sections if s in report_str]
    score = len(found) / len(required_sections)

    return EvaluationResult(
        key="report_quality",
        score=score,
        comment=f"Found {len(found)}/{len(required_sections)} report sections: {found}",
    )


# ══════════════════════════════════════════════════════════════
# EVALUATOR 5: Data Integrity (NEW)
# ══════════════════════════════════════════════════════════════
def evaluate_data_integrity(run: Run, example_output=None) -> EvaluationResult:
    """
    Check that the agent didn't destroy too much data.
    Compares initial vs final row counts from the reports.
    """
    output = run.outputs or {}

    initial = output.get("initial_report", {})
    final = output.get("final_report", {})

    init_rows = initial.get("dataset_info", {}).get("rows", 0)
    final_rows = final.get("dataset_info", {}).get("rows", 0)

    if init_rows == 0:
        return EvaluationResult(
            key="data_integrity",
            score=0.5,
            comment="Could not determine initial row count.",
        )

    retention_pct = (final_rows / init_rows) * 100
    loss_pct = 100 - retention_pct

    if loss_pct > 30:
        score = 0.2
        verdict = f"CRITICAL: Lost {loss_pct:.1f}% of data ({init_rows} → {final_rows})"
    elif loss_pct > 15:
        score = 0.6
        verdict = f"WARNING: Lost {loss_pct:.1f}% of data ({init_rows} → {final_rows})"
    elif loss_pct > 5:
        score = 0.85
        verdict = f"ACCEPTABLE: Lost {loss_pct:.1f}% of data ({init_rows} → {final_rows})"
    else:
        score = 1.0
        verdict = f"EXCELLENT: Only {loss_pct:.1f}% data loss ({init_rows} → {final_rows})"

    return EvaluationResult(
        key="data_integrity",
        score=score,
        comment=verdict,
    )
