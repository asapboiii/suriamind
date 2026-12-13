import json

from langchain_core.tools import tool

from suriamind.alerts import templates
from suriamind.alerts.notify import notify_text
from suriamind.services import memory


@tool
def send_alert(message: str) -> str:
    """Send a short plain-language Telegram alert to the homeowner."""
    sent = notify_text(templates.agent_note(message))
    memory.log_event("alert", message[:120])
    return json.dumps({"sent": sent})
