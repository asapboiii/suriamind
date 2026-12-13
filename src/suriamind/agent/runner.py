"""Run the agent once, or forever every AGENT_INTERVAL_MINUTES (default 5)."""
from __future__ import annotations

import logging
import time
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage

from suriamind.agent.graph import build_graph
from suriamind.config import get_settings
from suriamind.services import memory

log = logging.getLogger(__name__)


def default_state() -> dict:
    """Simulated inverter/battery readings (no hardware — see the project scope)."""
    return {"current_output_kw": 3.5, "battery_pct": 67.0, "grid_price": 0.38}


def build_context(current_output_kw: float, battery_pct: float, grid_price: float,
                  image_path: str | None = None) -> str:
    lines = [
        "Current system state:",
        f"- Panel output: {current_output_kw} kW",
        f"- Battery: {battery_pct}%",
        f"- Grid price: RM {grid_price}/kWh",
        f"- Time: {datetime.now().strftime('%A %d %b %Y %I:%M %p')}",
    ]
    if image_path:
        lines.append(f"- A panel photo is available at: {image_path}")
    lines.append("Run your cycle: weather, forecast, anomaly check, energy decision, alert if needed.")
    return "\n".join(lines)


def run_cycle(current_output_kw: float = 3.5, battery_pct: float = 67.0,
              grid_price: float = 0.38, image_path: str | None = None, llm=None) -> dict:
    graph = build_graph(llm)
    state = {
        "messages": [HumanMessage(content=build_context(
            current_output_kw, battery_pct, grid_price, image_path))],
        "current_output": current_output_kw, "battery_pct": battery_pct,
        "grid_price": grid_price, "cycle": 0,
    }
    result = graph.invoke(state, config={"recursion_limit": 40})

    tool_calls = [tc["name"] for m in result["messages"] if isinstance(m, AIMessage)
                  for tc in (m.tool_calls or [])]
    final = next((m.content for m in reversed(result["messages"])
                  if isinstance(m, AIMessage) and m.content), "")
    memory.log_event("cycle", f"{result['cycle']} steps; tools: {', '.join(tool_calls) or 'none'}")
    return {"summary": final, "steps": result["cycle"], "tool_calls": tool_calls}


def run_forever(interval_minutes: int | None = None, state_fn=default_state) -> None:
    """The 'every 5 minutes, no manual involvement' loop from the proposal."""
    interval = interval_minutes or get_settings().agent_interval_minutes
    log.info("Agent loop started — every %d min. Ctrl+C to stop.", interval)
    while True:
        try:
            out = run_cycle(**state_fn())
            log.info("Cycle done: %s", out["summary"][:200])
        except KeyboardInterrupt:
            raise
        except Exception:
            log.exception("Cycle failed — will retry next interval")
        time.sleep(interval * 60)
