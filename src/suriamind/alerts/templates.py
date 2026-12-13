"""Alert message text (pure functions — easy to test, no network).

Messages use Telegram's HTML mode, so every value that is not fixed text is
escaped with `_e()`. Without this, a single "<" or "&" in a reason, a name or
an AI-written note makes Telegram reject the whole message.
"""
from __future__ import annotations

from datetime import datetime
from html import escape


def _e(value) -> str:
    return escape(str(value), quote=False)


def _stamp(when: datetime | None = None) -> str:
    return (when or datetime.now()).strftime("%d %b %Y, %I:%M %p")


def connected() -> str:
    return "✅ <b>SuriaMind</b>\n\nTelegram is connected. Your alerts will appear here."


def agent_note(message: str) -> str:
    return f"🤖 <b>SuriaMind</b>\n\n{_e(message)}"


def morning(name: str, forecast_kwh: float, best_time: str, battery_pct: float,
            label: str = "Today's forecast") -> str:
    return (f"☀️ <b>SuriaMind — Good morning, {_e(name)}!</b>\n\n"
            f"{_e(label)}: <b>{forecast_kwh:.1f} kWh</b>\n"
            f"Best time for heavy appliances: <b>{_e(best_time)}</b>\n"
            f"Battery: <b>{battery_pct:.0f}%</b>\n\n"
            "<i>SuriaMind is managing your energy automatically.</i>")


def decision(action: str, reason: str, confidence: float) -> str:
    emoji = {"store": "🔋", "sell": "💸", "use": "⚡"}.get(action, "ℹ️")
    return (f"{emoji} <b>SuriaMind — Energy Decision</b>\n\n"
            f"Action: <b>{_e(action.upper())}</b>\nReason: {_e(reason)}\nConfidence: {confidence:.0f}%")


def cv_fault(panel_id: str, fault_type: str, confidence, severity: str, recommendation: str,
             when: datetime | None = None, marked: str = "") -> str:
    emoji = "🔴" if severity == "critical" else "🟡"
    conf = f"{confidence}%" if confidence is not None else "n/a (heuristic)"
    marked_line = f"Marked: {_e(marked)}\n" if marked else ""
    return (f"{emoji} <b>SuriaMind — Panel Fault Detected</b>\n\n"
            f"Panel: <b>{_e(panel_id)}</b>\n"
            f"Fault: <b>{_e(fault_type.replace('_', ' ').title())}</b>\n"
            f"Confidence: {_e(conf)}\nSeverity: {_e(severity.upper())}\n{marked_line}\n"
            f"Recommendation: {_e(recommendation)}\n\n<i>{_stamp(when)}</i>")


def daily_report(generated: float, consumed: float, sold: float, savings: float,
                 battery: float, tomorrow: float | None, when: datetime | None = None) -> str:
    tomorrow_txt = f"{tomorrow:.1f} kWh" if tomorrow is not None else "n/a"
    return (f"📊 <b>SuriaMind — Daily Report</b>\n{(when or datetime.now()).strftime('%A, %d %b %Y')}\n\n"
            f"⚡ Generated:    <b>{generated:.1f} kWh</b>\n"
            f"🏠 Used:         <b>{consumed:.1f} kWh</b>\n"
            f"💸 Sold to TNB:  <b>{sold:.1f} kWh</b>\n"
            f"💰 Bill savings: <b>RM {savings:.2f}</b>\n"
            f"🔋 Battery:      <b>{battery:.0f}%</b>\n\n"
            f"Tomorrow: {tomorrow_txt}")


def anomaly(actual_kw: float, expected_kw: float, severity: str, method: str,
            when: datetime | None = None, drop_pct: float | None = None) -> str:
    """`drop_pct` overrides the shortfall computed from the (possibly rounded) kW values."""
    emoji = "🔴" if severity == "critical" else "🟡"
    if drop_pct is not None:
        drop = drop_pct
    else:
        drop = (expected_kw - actual_kw) / expected_kw * 100 if expected_kw > 0 else 0.0
    return (f"{emoji} <b>SuriaMind — Low Output Detected</b>\n\n"
            f"Output now: <b>{actual_kw:.2f} kW</b> (expected about {expected_kw:.2f} kW)\n"
            f"Shortfall: <b>{drop:.0f}%</b>\nSeverity: {_e(severity.upper())}\n\n"
            "Your panels are producing less than the weather allows. "
            "Send a photo of the panels to SuriaMind for a diagnosis.\n\n"
            f"<i>Detected by {_e(method)} · {_stamp(when)}</i>")
