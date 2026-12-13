"""Telegram Bot API client (text and photo messages).

Setup: @BotFather → /newbot → token → TELEGRAM_BOT_TOKEN
       @userinfobot → /start → id  → TELEGRAM_CHAT_ID
If credentials are missing the message is logged instead of sent, so the rest of
the system keeps working in development.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

from suriamind.config import get_settings

log = logging.getLogger(__name__)
API = "https://api.telegram.org/bot{token}/{method}"


def _post(method: str, **kwargs) -> requests.Response:
    """POST to the Bot API; if Telegram says 'too many requests', wait and retry once."""
    url = API.format(token=get_settings().telegram_token, method=method)
    r = requests.post(url, **kwargs)
    if r.status_code == 429:
        wait = r.json().get("parameters", {}).get("retry_after", 5)
        log.warning("Telegram rate limit — waiting %ss", wait)
        time.sleep(min(float(wait), 60))
        for fh in (kwargs.get("files") or {}).values():
            fh.seek(0)
        r = requests.post(url, **kwargs)
    return r


def send_text(text: str) -> bool:
    s = get_settings()
    if not s.telegram_enabled:
        log.info("[telegram disabled] %s", text.replace("\n", " | ")[:200])
        return False
    try:
        r = _post("sendMessage",
                  data={"chat_id": s.telegram_chat_id, "text": text, "parse_mode": "HTML"},
                  timeout=10)
        r.raise_for_status()
        return True
    except requests.RequestException as exc:
        log.error("Telegram text failed: %s", exc)
        return False


def send_photo(image_path: str | Path, caption: str) -> bool:
    s = get_settings()
    if not s.telegram_enabled:
        log.info("[telegram disabled] photo %s | %s", image_path, caption.replace("\n", " | ")[:200])
        return False
    try:
        with open(image_path, "rb") as fh:
            r = _post("sendPhoto",
                      data={"chat_id": s.telegram_chat_id, "caption": caption, "parse_mode": "HTML"},
                      files={"photo": fh}, timeout=30)
        r.raise_for_status()
        return True
    except (requests.RequestException, OSError) as exc:
        log.error("Telegram photo failed: %s", exc)
        return False
