"""The data that flows through the agent graph."""
from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # add_messages APPENDS new messages; without it every node would overwrite the
    # history and the LLM would lose its own tool calls.
    messages: Annotated[list, add_messages]
    current_output: float
    battery_pct: float
    grid_price: float
    cycle: int
