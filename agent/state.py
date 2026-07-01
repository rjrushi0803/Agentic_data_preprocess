"""
State definitions for the Agentic Preprocessor graph.

Holds all mutable data flowing through the LangGraph:
  • messages        — LLM conversation history
  • data            — the active DataFrame (Polars)
  • raw_data        — immutable copy of the original data (for reviewer comparison)
  • initial_report  — JSON from the first data quality scan
  • final_report    — JSON from the post-cleaning scan
  • planned_actions — list of actions the planner proposes (for HITL review)
  • human_approved  — flag set after HITL approval
  • reviewer_feedback — critique from the reviewer agent
  • iteration       — current review loop count (prevents infinite loops)
"""

from pydantic import BaseModel, ConfigDict, Field
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from typing import Annotated, List, Dict, Any, Optional
import polars as pl


class State(BaseModel):
    """Core graph state. LangGraph merges returned dicts into this automatically."""

    messages: Annotated[List[BaseMessage], add_messages]

    # ── Data ──
    data: Any = None               # Polars DataFrame (active, mutable)
    raw_data: Any = None            # Polars DataFrame (original, immutable)

    # ── Reports ──
    initial_report: Dict[str, Any] = Field(default_factory=dict)
    final_report: Dict[str, Any] = Field(default_factory=dict)

    # ── HITL & Planning ──
    planned_actions: List[str] = Field(default_factory=list)
    human_approved: bool = False

    # ── Reviewer ──
    reviewer_feedback: str = ""
    iteration: int = 0  # prevent infinite reviewer loops (max 2)

    model_config = ConfigDict(arbitrary_types_allowed=True)
