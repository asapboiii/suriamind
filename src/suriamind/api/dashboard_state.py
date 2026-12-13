"""In-memory dashboard state (simulated household: no real inverter or battery).

Deliberately simple: one household, one process. A real deployment would read an
inverter API and persist to a database; that is future work, not this FYP.
"""
from __future__ import annotations

from datetime import datetime

from suriamind.config import get_settings
from suriamind.services.weather import estimate_pv_kw

# Simulated panel condition: 1.0 = healthy. Panel-C is partly soiled/shaded.
PANEL_LAYOUT = [("Panel-A", "North", 1.00), ("Panel-B", "South", 1.00),
                ("Panel-C", "East", 0.82), ("Panel-D", "West", 0.98)]


class DashboardState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        s = get_settings()
        self.data = {
            "homeowner": s.homeowner_name, "location": "Shah Alam, Selangor",
            "current_output_kw": 3.5, "battery_pct": 67.0, "grid_price_rm": 0.38,
            "total_today_kwh": 18.4, "used_today_kwh": 11.2, "sold_today_kwh": 4.2,
            "savings_today_rm": 8.30, "simulated": True,
            "last_decision": "store", "last_reason": "No decision yet", "last_confidence": 0,
            "last_updated": datetime.now().isoformat(),
            "panels": [], "agent_log": [], "cv_results": [],
        }
        self.refresh_panels(irradiance_wm2=0.0)

    def refresh_panels(self, irradiance_wm2: float) -> None:
        """Recompute per-panel output vs expected for the given irradiance."""
        s = get_settings()
        per_panel_kwp = s.household_kwp / max(1, s.panel_count)
        expected = estimate_pv_kw(irradiance_wm2, per_panel_kwp)
        panels = []
        for pid, loc, health in PANEL_LAYOUT[: s.panel_count]:
            output = expected * health
            drop = (expected - output) / expected * 100 if expected > 0.05 else 0.0
            panels.append({
                "id": pid, "location": loc, "output_kw": round(output, 2),
                "expected_kw": round(expected, 2), "drop_pct": round(drop),
                "status": "warning" if drop > s.anomaly_drop_threshold else "normal",
            })
        self.data["panels"] = panels
        self.data["current_output_kw"] = round(sum(p["output_kw"] for p in panels), 2)

    def add_log(self, kind: str, message: str) -> None:
        self.data["agent_log"].insert(
            0, {"time": datetime.now().strftime("%I:%M %p"), "type": kind, "message": message})
        del self.data["agent_log"][20:]

    def apply_decision(self, decision: str, reason: str, confidence: int, log: bool = True) -> None:
        self.data.update(last_decision=decision, last_reason=reason, last_confidence=confidence,
                         last_updated=datetime.now().isoformat())
        if log:
            self.add_log("decision", f"{decision.upper()} — {reason}")

    def snapshot(self) -> dict:
        self.data["last_updated"] = datetime.now().isoformat()
        return self.data


dashboard = DashboardState()
