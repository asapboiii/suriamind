"""High-level helpers: build the message, then send it."""
from __future__ import annotations

import logging
from pathlib import Path

from suriamind.alerts import telegram, templates
from suriamind.services import users

log = logging.getLogger(__name__)


def notify_text(message: str) -> bool:
    return telegram.send_text(message)


def notify_decision(action: str, reason: str, confidence: float) -> bool:
    return telegram.send_text(templates.decision(action, reason, confidence))


def notify_morning(forecast_kwh: float, best_time: str, battery_pct: float) -> bool:
    return telegram.send_text(
        templates.morning(users.homeowner_name(), forecast_kwh, best_time, battery_pct))


def notify_cv_fault(image_path: str, panel_id: str, result: dict) -> bool:
    """Send the photo with each marked spot boxed and numbered (the plain photo if drawing fails)."""
    regions = result.get("regions") or []
    n, how = len(regions), result.get("region_method")
    marked = (f"{n} spot{'s' if n != 1 else ''} boxed on the photo" if how == "spots" and n else
              f"{n} area{'s' if n != 1 else ''} the model relied on" if how == "attention" and n else "")
    caption = templates.cv_fault(panel_id, result["fault_type"], result.get("confidence"),
                                 result["severity"], result["recommendation"], marked=marked)
    photo, drawn = image_path, None
    if n:
        try:
            from suriamind.vision.locate import draw
            out = Path(image_path).with_name(Path(image_path).stem + "_marked.jpg")
            drawn = draw(image_path, result, out)
            photo = str(drawn)
        except Exception as exc:  # never lose the alert because the drawing failed
            log.warning("Could not draw the marked photo (%s); sending the plain one", exc)
    try:
        return telegram.send_photo(photo, caption)
    finally:
        if drawn is not None:
            Path(drawn).unlink(missing_ok=True)
