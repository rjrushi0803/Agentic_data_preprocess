"""
Agentic Preprocessor — CLI Entry Point.

Usage:
    python main.py --project my_project --path data/dataset.csv --target target_col

Optional:
    --provider ollama|vllm    (default: ollama)
    --no-hitl                 (skip human-in-the-loop, auto-approve everything)
    --recursion-limit N       (default: 50)

Output:
    ./<project>/
        ├── processed_<filename>.csv
        ├── initial_report.json
        ├── final_report.json
        └── <EDA plots>
"""

import os
import sys
import argparse
import polars as pl

from dotenv import load_dotenv

from agent.llm_config import load_llm
from agent.prompt import prompt_maker
from agent.graph import build_graph
from tools.registry import make_tools
from tools.report import save_report_json


load_dotenv()
os.environ.setdefault("LANGCHAIN_PROJECT", "agentic_preprocessor")


def main():
    parser = argparse.ArgumentParser(
        description="Agentic Preprocessor — LLM-driven data preprocessing with HITL and dual-agent review.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --project boston --path data/boston_housing.csv --target MEDV
  python main.py --project california --path data/california_housing.csv --target MedHouseVal --no-hitl
  python main.py --project my_data --path data/my_data.csv --target label --provider vllm
        """,
    )

    parser.add_argument("--project", required=True, help="Project name (output directory).")
    parser.add_argument("--path", required=True, help="Path to the dataset in .csv format.")
    parser.add_argument("--target", required=True, help="Target column name.")
    parser.add_argument(
        "--provider",
        default="ollama",
        choices=["ollama", "vllm"],
        help="LLM provider (default: ollama).",
    )
    parser.add_argument(
        "--no-hitl",
        action="store_true",
        help="Skip human-in-the-loop, auto-approve all decisions.",
    )
    parser.add_argument(
        "--recursion-limit",
        type=int,
        default=50,
        help="Max LangGraph recursion limit (default: 50).",
    )

    args = parser.parse_args()

    # ── Validate input ──
    if not os.path.exists(args.path):
        print(f"❌ File not found: {args.path}")
        sys.exit(1)

    # ── Create output directory ──
    os.makedirs(args.project, exist_ok=True)
    print(f"\n{'=' * 70}")
    print(f"  AGENTIC PREPROCESSOR v1.0")
    print(f"{'=' * 70}")
    print(f"  Project  : {args.project}")
    print(f"  Dataset  : {args.path}")
    print(f"  Target   : {args.target}")
    print(f"  Provider : {args.provider}")
    print(f"  HITL     : {'disabled' if args.no_hitl else 'enabled'}")
    print(f"{'=' * 70}\n")

    # ── Load dataset ──
    print("📂 Loading dataset...")
    try:
        df = pl.read_csv(args.path, infer_schema_length=10000)
        filename = "processed_" + os.path.basename(args.path)
    except Exception as e:
        print(f"❌ Failed to read CSV: {e}")
        sys.exit(1)

    if args.target not in df.columns:
        print(f"❌ Target column '{args.target}' not found.")
        print(f"   Available columns: {df.columns}")
        sys.exit(1)

    print(f"   Shape: {df.shape}")
    print(f"   Columns: {df.columns[:10]}{'...' if len(df.columns) > 10 else ''}\n")

    # ── Initialize LLM ──
    print(f"🤖 Loading LLM ({args.provider})...")
    llm = load_llm(provider=args.provider)

    # ── Shared mutable data store ──
    data_store = {
        "df": None,
        "raw_df": None,
        "initial_report": None,
        "final_report": None,
    }

    # ── Create tools ──
    tools = make_tools(df, data_store)
    print(f"🔧 Loaded {len(tools)} tools.\n")

    # ── Build prompt/state ──
    initial_state = prompt_maker(
        df=df,
        project=args.project,
        target=args.target,
    )

    # ── Build graph ──
    graph = build_graph(llm=llm, tools=tools, data_store=data_store)

    # ── If no HITL, redirect stdin to auto-approve ──
    if args.no_hitl:
        # The human_review_node checks sys.stdin.isatty()
        # In no-hitl mode, we can just pipe 'A' to it
        # Actually, the node already handles non-interactive mode.
        # But let's ensure it works by setting an env var.
        os.environ["AGENTIC_AUTO_APPROVE"] = "1"

    # ── Run the graph ──
    print("🚀 Starting preprocessing workflow...\n")

    # Use stream instead of invoke to see intermediate steps
    final_state = None
    for event in graph.stream(
        initial_state,
        config={"recursion_limit": args.recursion_limit},
        stream_mode="values"
    ):
        # Print the latest message
        if "messages" in event and event["messages"]:
            last_message = event["messages"][-1]
            last_message.pretty_print()
            
        final_state = event

    result = final_state

    # ── Save outputs ──
    print("\n" + "=" * 70)
    print("💾 SAVING OUTPUTS")
    print("=" * 70)

    # Save processed dataset
    output_path = os.path.join(args.project, filename)
    if data_store["df"] is not None:
        data_store["df"].write_csv(output_path)
        print(f"  ✅ Processed dataset → {output_path}")
    else:
        print("  ⚠️  No processed data available.")

    # Save reports
    if data_store.get("initial_report"):
        save_report_json(
            data_store["initial_report"],
            os.path.join(args.project, "initial_report.json"),
        )

    if data_store.get("final_report"):
        save_report_json(
            data_store["final_report"],
            os.path.join(args.project, "final_report.json"),
        )

    # ── Print final summary ──
    print("\n" + "=" * 70)
    print("✅ WORKFLOW COMPLETED SUCCESSFULLY")
    print("=" * 70)

    # Print last AI message
    last_msg = ""
    for msg in reversed(result["messages"]):
        if hasattr(msg, "content") and msg.content:
            last_msg = msg.content
            break

    print(f"\n{'#' * 10} Agent Final Message {'#' * 10}\n")
    print(last_msg)

    if data_store["df"] is not None:
        print(f"\n📊 Final Dataset Shape: {data_store['df'].shape}")
    print(f"📋 Initial Report: {'✅' if data_store.get('initial_report') else '❌'}")
    print(f"📋 Final Report: {'✅' if data_store.get('final_report') else '❌'}")
    print(f"📁 Outputs saved to: ./{args.project}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
