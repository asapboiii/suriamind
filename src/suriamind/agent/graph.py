"""LangGraph definition: agent node ⇄ tool node (the ReAct loop).

   START → agent ──(tool calls?)──► tools ─┐
             ▲                              │
             └──────────────────────────────┘
             └─(no tool calls)──► END
"""
from __future__ import annotations

from langchain_core.messages import SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from suriamind.agent.prompts import system_prompt
from suriamind.agent.state import AgentState
from suriamind.agent.tools import ALL_TOOLS
from suriamind.config import get_settings

MAX_STEPS = 12  # safety net against runaway loops


def get_llm():
    """DeepSeek V3 through its OpenAI-compatible endpoint."""
    from langchain_openai import ChatOpenAI

    s = get_settings()
    return ChatOpenAI(model=s.deepseek_model, api_key=s.deepseek_api_key,
                      base_url=s.deepseek_base_url, temperature=0.1)


def build_graph(llm=None):
    """Compile the agent. Pass `llm` to inject a fake model in tests."""
    llm = (llm or get_llm()).bind_tools(ALL_TOOLS)

    def agent_node(state: AgentState):
        reply = llm.invoke([SystemMessage(content=system_prompt()), *state["messages"]])
        return {"messages": [reply], "cycle": state["cycle"] + 1}

    def route(state: AgentState):
        last = state["messages"][-1]
        wants_tools = bool(getattr(last, "tool_calls", None))
        return "tools" if wants_tools and state["cycle"] < MAX_STEPS else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
