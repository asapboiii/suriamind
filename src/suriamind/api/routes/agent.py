"""POST /agent/run — one agent cycle.

With a DeepSeek key it runs the full LangGraph agent (mode "llm"); without one it
runs the same tools directly (mode "rules") so the dashboard works out of the box.
"""
import logging

from fastapi import APIRouter

from suriamind.agent.runner import run_cycle
from suriamind.api.dashboard_state import dashboard
from suriamind.api.live_alerts import make_decision
from suriamind.config import get_settings

router = APIRouter(prefix="/agent", tags=["agent"])
log = logging.getLogger(__name__)


@router.post("/run")
def run():
    s = get_settings()
    decision, w, fc = make_decision()
    state = dashboard.data

    response = {"status": "success", "mode": "rules", "weather": w,
                "forecast": fc["total_kwh"], "decision": decision.to_dict()}
    if s.llm_enabled:
        try:
            out = run_cycle(state["current_output_kw"], state["battery_pct"], state["grid_price_rm"])
            response.update(mode="llm", summary=out["summary"], tool_calls=out["tool_calls"])
        except Exception as exc:  # LLM/network failure must not break the dashboard
            log.exception("LLM cycle failed")
            response["llm_error"] = str(exc)
    return response
