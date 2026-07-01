"""
LangGraph definition for the Agentic Preprocessor.

Graph topology:
    ┌──────────────┐
    │ primary_agent │ ← ReAct agent with tools
    └──────┬───────┘
           │
    ┌──────▼───────┐
    │ human_review  │ ← HITL: user approves / rejects plan
    └──────┬───────┘
           │
    ┌──────▼───────┐
    │reviewer_agent │ ← Compares initial vs final report
    └──────┬───────┘
           │
       ┌───▼───┐
       │  END  │  or  loop back to primary_agent (if rejected)
       └───────┘

The primary_agent is a LangGraph prebuilt ReAct agent that has
access to all preprocessing tools. After it finishes, the reviewer
checks its work and can send it back for corrections (max 2 iterations).
"""

from functools import partial
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage

from agent.state import State
from agent.prompt import REVIEWER_PROMPT


# ─────────────────────────────────────────────────────────────
# NODE: Primary Agent (ReAct)
# ─────────────────────────────────────────────────────────────
def primary_agent_node(state: State, agent, data_store: dict) -> dict:
    """
    Invoke the ReAct agent. The agent has tools bound and will
    autonomously call them based on the prompt instructions.
    """
    response = agent.invoke({"messages": state.messages})

    return {
        "messages": response["messages"],
        "data": data_store["df"],
        "initial_report": data_store.get("initial_report", {}),
        "final_report": data_store.get("final_report", {}),
    }


# ─────────────────────────────────────────────────────────────
# NODE: Human Review (HITL)
# ─────────────────────────────────────────────────────────────
def human_review_node(state: State) -> dict:
    """
    Pause execution and display the agent's work to the user.
    The user can approve or provide feedback.

    In non-interactive mode (e.g., CI/CD), auto-approve.
    """
    import sys

    # Extract the last AI message for display
    last_ai_msg = ""
    for msg in reversed(state.messages):
        if isinstance(msg, AIMessage) and msg.content:
            last_ai_msg = msg.content
            break

    print("\n" + "=" * 80)
    print("🔍 HUMAN REVIEW CHECKPOINT")
    print("=" * 80)
    print("\nThe agent has completed preprocessing. Here is its summary:\n")
    print(last_ai_msg[:2000])  # truncate for readability
    if len(last_ai_msg) > 2000:
        print("\n... [truncated — full summary available in final report]")
    print("\n" + "-" * 80)

    import os

    # Auto-approve if --no-hitl flag was set
    auto_approve = os.environ.get("AGENTIC_AUTO_APPROVE", "0") == "1"

    # Check if running interactively
    if sys.stdin.isatty() and not auto_approve:
        print("\nOptions:")
        print("  [A] Approve and continue to review")
        print("  [R] Reject and provide feedback")
        print("  [S] Skip review and finalize")

        choice = input("\nYour choice (A/R/S): ").strip().upper()

        if choice == "R":
            feedback = input("Your feedback for the agent: ").strip()
            return {
                "human_approved": False,
                "reviewer_feedback": f"HUMAN FEEDBACK: {feedback}",
            }
        elif choice == "S":
            return {"human_approved": True}
        else:
            return {"human_approved": True}
    else:
        # Non-interactive or auto-approve: skip HITL
        print("[AUTO] Auto-approve mode — skipping human review.")
        return {"human_approved": True}


# ─────────────────────────────────────────────────────────────
# NODE: Reviewer Agent
# ─────────────────────────────────────────────────────────────
def reviewer_agent_node(state: State, llm) -> dict:
    """
    The Reviewer compares initial_report vs final_report and decides
    whether the preprocessing was acceptable.
    """
    initial = state.initial_report
    final = state.final_report
    iteration = state.iteration

    # Build the reviewer's input
    review_input = f"""
    {REVIEWER_PROMPT}

    ═══════════════════════════════════════════
    INITIAL REPORT:
    ═══════════════════════════════════════════
    {initial}

    ═══════════════════════════════════════════
    FINAL REPORT:
    ═══════════════════════════════════════════
    {final}

    Current iteration: {iteration + 1} / 2
    """

    response = llm.invoke([HumanMessage(content=review_input)])
    verdict_text = response.content

    print("\n" + "=" * 80)
    print("📋 REVIEWER VERDICT")
    print("=" * 80)
    print(verdict_text)
    print("=" * 80)

    return {
        "reviewer_feedback": verdict_text,
        "iteration": iteration + 1,
    }


# ─────────────────────────────────────────────────────────────
# ROUTING: Should we loop back or finish?
# ─────────────────────────────────────────────────────────────
def should_retry(state: State) -> str:
    """
    After the reviewer, decide whether to retry or finish.
    - If human rejected → retry (send feedback back to primary agent)
    - If reviewer says REJECTED and iteration < 2 → retry
    - Otherwise → finish
    """
    # Human rejection always triggers retry
    if not state.human_approved and state.reviewer_feedback:
        if state.iteration < 2:
            return "retry"

    # Reviewer rejection
    feedback = state.reviewer_feedback.upper()
    if "REJECTED" in feedback and state.iteration < 2:
        return "retry"

    return "finish"


def route_after_human(state: State) -> str:
    """Route after human review node."""
    if not state.human_approved:
        return "retry"
    return "review"


# ─────────────────────────────────────────────────────────────
# GRAPH BUILDER
# ─────────────────────────────────────────────────────────────
def build_graph(
    llm,
    tools: list,
    data_store: dict,
):
    """
    Build and compile the full preprocessing graph.

    Parameters
    ----------
    llm : ChatOpenAI
        The LLM instance (already loaded).
    tools : list
        List of LangChain tool objects.
    data_store : dict
        Shared mutable data store for tools.

    Returns
    -------
    CompiledGraph
        Ready to invoke with an initial State.
    """
    # Bind tools to the LLM
    llm_with_tools = llm.bind_tools(tools)

    # Create the ReAct agent executor
    react_agent = create_react_agent(llm_with_tools, tools)

    # Bind data_store to the primary node
    primary_node = partial(
        primary_agent_node,
        agent=react_agent,
        data_store=data_store,
    )

    # Bind LLM to reviewer
    reviewer_node = partial(reviewer_agent_node, llm=llm)

    # ── Build the StateGraph ──
    builder = StateGraph(State)

    # Add nodes
    builder.add_node("primary_agent", primary_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("reviewer", reviewer_node)

    # Set entry point
    builder.set_entry_point("primary_agent")

    # Primary agent → Human review
    builder.add_edge("primary_agent", "human_review")

    # Human review → conditional
    builder.add_conditional_edges(
        "human_review",
        route_after_human,
        {
            "retry": "primary_agent",   # human rejected → redo
            "review": "reviewer",       # human approved → reviewer checks
        },
    )

    # Reviewer → conditional
    builder.add_conditional_edges(
        "reviewer",
        should_retry,
        {
            "retry": "primary_agent",   # reviewer rejected → redo
            "finish": END,              # all good → end
        },
    )

    return builder.compile()
