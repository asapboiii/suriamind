"""Sends (or, in dry-run mode, prints) the simulation's Telegram messages.

Each message gets a small header showing the *simulated* time, so on your phone
you can tell a replay from live alerts. Telegram allows roughly one message per
second per chat, so messages are spaced out, and there is a hard cap per run.
"""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from suriamind.alerts import telegram

log = logging.getLogger(__name__)


def banner(when: datetime) -> str:
    return f"🧪 <i>Replay · {when:%a %d %b %Y, %H:%M}</i>\n\n"


def _plain(html: str) -> str:
    return re.sub(r"</?[bi]>", "", html)


class Notifier:
    def __init__(self, dry_run: bool, min_interval_s: float = 1.1, max_messages: int = 60,
                 printer: Callable[[str], None] = print) -> None:
        self.dry_run = dry_run
        self.min_interval_s = 0.0 if dry_run else min_interval_s
        self.max_messages = max_messages
        self.printer = printer
        self.sent: list[dict] = []
        self.failed = 0
        self._last = 0.0

    def _ready(self) -> bool:
        if len(self.sent) >= self.max_messages:
            log.warning("Message cap (%d) reached — further alerts are only logged", self.max_messages)
            return False
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        return True

    def text(self, kind: str, body: str, when: datetime) -> None:
        if not self._ready():
            return
        msg = banner(when) + body
        ok = True
        if self.dry_run:
            self.printer(f"\n📱 [{kind}]\n{_plain(msg)}\n")
        else:
            ok = telegram.send_text(msg)
        self._record(kind, when, ok)

    def photo(self, kind: str, image: Path, caption: str, when: datetime) -> None:
        if not self._ready():
            return
        msg = banner(when) + caption
        ok = True
        if self.dry_run:
            self.printer(f"\n📱 [{kind}] (photo: {image})\n{_plain(msg)}\n")
        else:
            ok = telegram.send_photo(image, msg)
        self._record(kind, when, ok)

    def _record(self, kind: str, when: datetime, ok: bool) -> None:
        self._last = time.monotonic()
        self.sent.append({"kind": kind, "sim_time": when.isoformat(), "delivered": ok})
        if not ok:
            self.failed += 1
            log.error("Telegram message '%s' was not delivered — check the token and chat id", kind)
