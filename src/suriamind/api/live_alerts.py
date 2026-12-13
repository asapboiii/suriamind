"""Live alert messages and the energy decision.

Shared by the dashboard (Run SuriaMind, Send to Telegram) and the autopilot, so an
alert sent automatically says exactly what its preview on the dashboard says.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from suriamind.alerts import templates
from suriamind.api.dashboard_state import dashboard
from suriamind.optimizer.rules import Decision, decide
from suriamind.services import users
from suriamind.services.forecast import forecast_next_hours
from suriamind.services.weather import current_weather

KINDS = ("test", "morning", "decision", "anomaly", "daily_report")


class NothingToSend(Exception):
    """The alert has nothing to report right now (e.g. no panel is underperforming)."""


def best_window(hourly: list[dict], width: int = 3) -> str:
    """Best `width`-hour window for heavy appliances, e.g. '11 AM – 2 PM'."""
    vals = [h["forecast_kw"] for h in hourly[:24]]
    if len(vals) < width or max(vals, default=0) <= 0:
        return "no solar expected"
    start = max(range(len(vals) - width + 1), key=lambda i: sum(vals[i:i + width]))
    first = datetime.fromisoformat(hourly[start]["datetime"])
    end = first + timedelta(hours=width)
    fmt = lambda d: d.strftime("%I %p").lstrip("0")  # noqa: E731
    return f"{fmt(first)} – {fmt(end)}"


def make_decision(log_only_changes: bool = False) -> tuple[Decision, dict, dict]:
    """Check the weather, forecast 24 h and decide store / sell / use.

    Returns (decision, weather, forecast). The autopilot passes log_only_changes=True so
    "What SuriaMind did" isn't filled with the same decision every few minutes.
    """
    w = current_weather()
    dashboard.refresh_panels(w["irradiance_wm2"])
    fc = forecast_next_hours(24)
    st = dashboard.data
    previous = st["last_decision"] if st["last_confidence"] else None
    d = decide(st["battery_pct"], fc["total_kwh"], st["grid_price_rm"], st["current_output_kw"])
    dashboard.apply_decision(d.decision, d.reason, d.confidence,
                             log=not log_only_changes or d.decision != previous)
    return d, w, fc


def worst_panel() -> dict | None:
    """The panel furthest below what the current sunlight allows, if it is flagged."""
    dashboard.refresh_panels(current_weather()["irradiance_wm2"])
    worst = max(dashboard.data["panels"], key=lambda p: p["drop_pct"], default=None)
    return worst if worst and worst["status"] != "normal" else None


def build_message(kind: str) -> str:
    """The exact Telegram text for `kind`. Raises NothingToSend or KeyError."""
    d = dashboard.data
    if kind == "test":
        return templates.connected()
    if kind == "morning":
        fc = forecast_next_hours(24)
        return templates.morning(users.homeowner_name(), fc["total_kwh"], best_window(fc["hourly"]),
                                 d["battery_pct"], label="Next 24 hours")
    if kind == "decision":
        if not d["last_confidence"]:
            raise NothingToSend("SuriaMind hasn't made a decision yet. Press Run SuriaMind first.")
        return templates.decision(d["last_decision"], d["last_reason"], d["last_confidence"])
    if kind == "daily_report":
        tomorrow = forecast_next_hours(24)["total_kwh"]
        return templates.daily_report(d["total_today_kwh"], d["used_today_kwh"], d["sold_today_kwh"],
                                      d["savings_today_rm"], d["battery_pct"], tomorrow)
    if kind == "anomaly":
        worst = worst_panel()
        if worst is None:
            raise NothingToSend("No panel is underperforming right now, so there is no "
                                "low-output alert to send.")
        severity = "critical" if worst["drop_pct"] >= 30 else "warning"
        return templates.anomaly(worst["output_kw"], worst["expected_kw"], severity,
                                 f"panel check ({worst['id']})", drop_pct=worst["drop_pct"])
    raise KeyError(kind)
