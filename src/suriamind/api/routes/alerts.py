"""Telegram alerts from the dashboard: see what each alert says and send it.

GET  /alerts                 → whether Telegram is set up + recent sends
GET  /alerts/auto            → the automatic alerts (autopilot) and when each was last sent
GET  /alerts/preview/{kind}  → the exact message text, without sending it
POST /alerts/send/{kind}     → build the message from the current state and send it
      kind: test | morning | decision | anomaly | daily_report
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from suriamind.alerts import telegram
from suriamind.api import live_alerts
from suriamind.api.autopilot import autopilot
from suriamind.config import get_settings
from suriamind.services import memory

router = APIRouter(prefix="/alerts", tags=["alerts"])
KINDS = live_alerts.KINDS


def build_message(kind: str) -> str:
    if kind not in KINDS:
        raise HTTPException(404, f"Unknown alert type '{kind}'. Use one of: {', '.join(KINDS)}.")
    try:
        return live_alerts.build_message(kind)
    except live_alerts.NothingToSend as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("")
def alerts_status():
    s = get_settings()
    return {"telegram_enabled": s.telegram_enabled, "kinds": list(KINDS),
            "history": memory.recent(15, kind="telegram")}


@router.get("/auto")
def automatic_alerts():
    """What the autopilot sends by itself, and when each alert was last sent."""
    return autopilot.status()


@router.get("/preview/{kind}")
def preview_alert(kind: str):
    return {"kind": kind, "message": build_message(kind)}


@router.post("/send/{kind}")
def send_alert(kind: str):
    message = build_message(kind)
    enabled = get_settings().telegram_enabled
    delivered = telegram.send_text(message) if enabled else False
    status = "delivered" if delivered else ("not configured" if not enabled else "failed")
    memory.log_event("telegram", f"{kind}: {status}")
    return {"kind": kind, "delivered": delivered, "telegram_enabled": enabled, "message": message}
