# Agentic Preprocessor

An **LLM-driven data preprocessing CLI** that uses a dual-agent LangGraph workflow to automatically clean, transform, and validate CSV datasets — with optional human-in-the-loop approval at each decision step.

---

## How It Works

1. A **Primary Agent** (ReAct) analyses the dataset and applies preprocessing tools (deduplication, imputation, outlier removal, transforms, class balancing, etc.).
2. A **Reviewer Agent** validates the work and either approves or rejects it.
3. Optionally, **you** are shown the agent's plan and can approve, reject, or modify it before it executes *(HITL mode)*.
4. Outputs — cleaned CSV, EDA plots, and JSON quality reports — are saved to a project folder.

```
CSV Input ──▶ Primary Agent ──▶ Human Review (optional) ──▶ Reviewer Agent ──▶ Cleaned Output
```

---

## Installation

> Requires **Python ≥ 3.12** and [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`.

### 1. Clone & enter the project

```bash
git clone https://github.com/rjrushi0803/Agentic_data_preprocess.git
cd Agentic_data_preprocess
```

### 2. Install dependencies

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

### 3. Configure environment

```bash
cp .env.example .env
# Open .env and fill in your LangSmith API key (required for tracing)
```

`.env` key settings:

| Variable | Description |
|---|---|
| `LANGSMITH_API_KEY` | LangSmith API key for tracing |
| `OLLAMA_MODEL` | Local model name (default: `qwen3:8b`) |
| `OLLAMA_BASE_URL` | Ollama server URL (default: `http://localhost:11434/v1`) |
| `VLLM_MODEL` | vLLM model name (default: `Qwen/Qwen3-8B`) |
| `VLLM_BASE_URL` | vLLM server URL (default: `http://localhost:8000/v1`) |

### 4. Start your LLM backend

**Ollama (default):**
```bash
ollama pull qwen3:8b
ollama serve
```

**vLLM (alternative):**
```bash
# Start vLLM server separately; configure VLLM_BASE_URL in .env
```

---

## Usage

```bash
python main.py --project <name> --path <csv_file> --target <target_column> [options]
```

| Argument | Required | Description |
|---|---|---|
| `--project` | ✅ | Output folder name |
| `--path` | ✅ | Path to input CSV file |
| `--target` | ✅ | Name of the target/label column |
| `--provider` | ❌ | `ollama` (default) or `vllm` |
| `--no-hitl` | ❌ | Skip human review; auto-approve all steps |
| `--recursion-limit` | ❌ | Max LangGraph steps (default: `50`) |

### Examples

```bash
# Interactive mode — you review and approve each step
python main.py --project boston --path data/boston_housing.csv --target MEDV

# Fully automated — no human input required
python main.py --project boston --path data/boston_housing.csv --target MEDV --no-hitl

# Use vLLM backend instead of Ollama
python main.py --project my_data --path data/my_data.csv --target label --provider vllm
```

### Output

All outputs are saved inside `./<project>/`:

```
boston/
├── processed_boston_housing.csv   # Cleaned dataset
├── initial_report.json            # Data quality report before cleaning
├── final_report.json              # Data quality report after cleaning
└── *.png                          # EDA plots
```

---

## Preprocessing Tools

| Tool | Purpose |
|---|---|
| `initial_data_report_tool` | Generate a full data quality report |
| `remove_duplicates_tool` | Drop duplicate rows |
| `simple_impute_tool` | Median/mode imputation for missing values |
| `knn_impute_tool` | KNN-based imputation for feature columns |
| `drop_nan_tool` | Drop rows where target is missing |
| `fix_outliers_tool` | IQR-based outlier removal |
| `log_transform_tool` | Log1p transform to fix skewed distributions |
| `box_cox_transform_tool` | Box-Cox transform (handles negative values) |
| `group_rare_categories_tool` | Bucket rare categories (<1%) into "Other" |
| `balance_dataset_tool` | SMOTE or undersampling for class imbalance |
| `final_data_report_tool` | Generate post-cleaning quality report |
| `plotting_tool` | Save publication-ready EDA plots |

---

## Project Structure

```
agentic_preprocessor/
├── main.py              # CLI entry point
├── pyproject.toml       # Project metadata & dependencies
├── .env.example         # Environment variable template
├── agent/
│   ├── graph.py         # LangGraph workflow (HITL + dual-agent)
│   ├── prompt.py        # System prompts for both agents
│   ├── state.py         # Shared workflow state definition
│   ├── llm_config.py    # LLM provider loader (Ollama / vLLM)
│   └── evaluators.py    # LangSmith evaluation metrics
└── tools/
    ├── registry.py      # Tool registration & LLM binding
    ├── report.py        # Polars-powered data quality reports
    ├── cleaning.py      # Deduplication, imputation, outliers
    ├── transforms.py    # Log, Box-Cox, rare category grouping
    ├── balancing.py     # SMOTE & undersampling
    └── plotting.py      # EDA visualisations
```
