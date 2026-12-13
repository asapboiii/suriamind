"""Tests the LangGraph wiring with a scripted fake LLM (no network, no API key)."""
import pytest

pytest.importorskip("langgraph")
from langchain_core.messages import AIMessage  # noqa: E402

from suriamind.agent.runner import run_cycle  # noqa: E402
from suriamind.services import memory  # noqa: E402


class FakeLLM:
    """Plays a fixed script of replies; mimics the two methods the graph uses."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        reply = self.script[self.calls]
        self.calls += 1
        return reply


def _call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def test_agent_loops_through_tools_then_finishes():
    llm = FakeLLM([
        AIMessage(content="", tool_calls=[_call("get_live_weather", {}, "c1"),
                                          _call("forecast_solar", {}, "c2")]),
        AIMessage(content="", tool_calls=[_call("optimize_energy", {
            "battery_pct": 10, "forecast_kwh": 12, "grid_price": 0.4, "current_kw": 2}, "c3")]),
        AIMessage(content="Storing energy because the battery is low."),
    ])
    out = run_cycle(llm=llm)
    assert out["tool_calls"] == ["get_live_weather", "forecast_solar", "optimize_energy"]
    assert out["steps"] == 3 and "Storing" in out["summary"]
    assert any(e["type"] == "cycle" for e in memory.recent(5))


def test_tool_results_are_fed_back_to_the_llm():
    seen = []

    class Spy(FakeLLM):
        def invoke(self, messages):
            seen.append(len(messages))
            return super().invoke(messages)

    llm = Spy([AIMessage(content="", tool_calls=[_call("get_live_weather", {}, "c1")]),
               AIMessage(content="done")])
    run_cycle(llm=llm)
    # SystemMessage + Human + AI(tool call) + Tool result = 4 → history is preserved
    assert seen == [2, 4]


def test_runaway_loop_is_stopped():
    endless = AIMessage(content="", tool_calls=[_call("get_live_weather", {}, "c")])
    out = run_cycle(llm=FakeLLM([endless] * 30))
    assert out["steps"] <= 12
