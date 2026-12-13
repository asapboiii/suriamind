"""Autopilot: SuriaMind's automatic decisions and Telegram alerts while the server runs.

Every minute it checks the clock; every AGENT_INTERVAL_MINUTES (default 5) it makes a
fresh store / sell / use decision. It sends, by itself:

  Morning forecast   once a day, 7:00–9:59 AM
  Energy decision    when the decision changes to store or sell (7 AM–9 PM, ≥3 h apart)
  Low output         when a panel is ANOMALY_DROP_THRESHOLD% below what the sunlight
                     allows (daytime, once per panel per day)
  Daily report       once a day, 8:00–10:59 PM

(Panel-fault photos are sent straight after a panel scan by routes/vision.py.)
The rules match the replay simulation (simulation/replay.py), so Chapter 4 results
describe the same behaviour. What was sent is kept in artifacts/autopilot.json, so a
restart never sends the same morning forecast or report twice.

Turn it off with AUTO_ALERTS=false in .env. It needs the server to keep running: if
the computer sleeps, nothing is sent until it wakes up.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta

from suriamind.alerts import telegram
from suriamind.api import live_alerts
from suriamind.api.dashboard_state import dashboard
from suriamind.config import get_paths, get_settings
from suriamind.services import memory
from suriamind.simulation.replay import (
    DECISION_MIN_GAP_H,
    MIN_EXPECTED_KW,
    MORNING_HOUR,
    NOTIFY_DECISIONS,
    QUIET_HOURS,
    REPORT_HOUR,
)

log = logging.getLogger(__name__)

WINDOW_HOURS = 3                    # a missed 7 AM forecast is still sent until 9:59 AM
DAYTIME = range(MORNING_HOUR, 19)   # low-output checks only while the sun is up
RETRY_MINUTES = 15                  # wait this long before retrying a failed send
CHECK_SECONDS = 60


def _hour(h: int) -> str:
    return datetime(2000, 1, 1, h).strftime("%I %p").lstrip("0")


class Autopilot:
    def __init__(self, clock: Callable[[], datetime] = datetime.now) -> None:
        self.clock = clock
        self._lock = threading.Lock()
        self._last_cycle: datetime | None = None
        self._last_check: datetime | None = None
        self._retry_after: dict[str, datetime] = {}

    # ── saved state ──────────────────────────────────────────────────────────
    @property
    def _file(self):
        return get_paths().root / "artifacts" / "autopilot.json"

    def _load(self) -> dict:
        try:
            data = json.loads(self._file.read_text())
        except (OSError, ValueError):
            data = {}
        data.setdefault("sent", {})            # kind → ISO time of the last delivered send
        data.setdefault("panels", {})          # panel id → date of its last low-output alert
        data.setdefault("previous_decision", None)
        return data

    def _save(self, data: dict) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(json.dumps(data, indent=2))

    # ── one check ────────────────────────────────────────────────────────────
    def tick(self, now: datetime | None = None) -> list[str]:
        """Do whatever is due at `now`. Returns the alert kinds that were delivered."""
        with self._lock:
            return self._tick(now or self.clock())

    def _tick(self, now: datetime) -> list[str]:
        s = get_settings()
        self._last_check = now
        if self._last_cycle is None or now - self._last_cycle >= timedelta(minutes=s.agent_interval_minutes):
            live_alerts.make_decision(log_only_changes=True)
            self._last_cycle = now
        if not s.telegram_enabled:
            return []

        st, today, h = self._load(), now.date().isoformat(), now.hour
        sent_today = lambda kind: st["sent"].get(kind, "")[:10] == today  # noqa: E731
        delivered: list[str] = []

        if MORNING_HOUR <= h < MORNING_HOUR + WINDOW_HOURS and not sent_today("morning"):
            if self._send("morning", now, st):
                delivered.append("morning")

        decision = dashboard.data["last_decision"]
        if decision != st["previous_decision"]:
            last = st["sent"].get("decision")
            gap_ok = last is None or now - datetime.fromisoformat(last) >= timedelta(hours=DECISION_MIN_GAP_H)
            if decision in NOTIFY_DECISIONS and h not in QUIET_HOURS and gap_ok:
                if self._send("decision", now, st):
                    delivered.append("decision")
                    st["previous_decision"] = decision
            else:  # 'use' is the normal state, and nights stay quiet: remember it, send nothing
                st["previous_decision"] = decision

        if h in DAYTIME:
            worst = live_alerts.worst_panel()
            expected = sum(p["expected_kw"] for p in dashboard.data["panels"])
            if worst and expected >= MIN_EXPECTED_KW and st["panels"].get(worst["id"]) != today:
                if self._send("anomaly", now, st):
                    delivered.append("anomaly")
                    st["panels"][worst["id"]] = today

        if REPORT_HOUR <= h < REPORT_HOUR + WINDOW_HOURS and not sent_today("daily_report"):
            if self._send("daily_report", now, st):
                delivered.append("daily_report")

        self._save(st)
        return delivered

    def _send(self, kind: str, now: datetime, st: dict) -> bool:
        if now < self._retry_after.get(kind, now):
            return False
        try:
            message = live_alerts.build_message(kind)
        except live_alerts.NothingToSend:
            return False
        ok = telegram.send_text(message)
        memory.log_event("telegram", f"{kind}: {'delivered' if ok else 'failed'} (automatic)")
        if ok:
            st["sent"][kind] = now.isoformat(timespec="seconds")
            self._retry_after.pop(kind, None)
        else:
            self._retry_after[kind] = now + timedelta(minutes=RETRY_MINUTES)
            log.error("Automatic %s alert was not delivered; retrying in %d minutes", kind, RETRY_MINUTES)
        return ok

    def record_photo_alert(self, delivered: bool) -> None:
        """Panel-fault photos are sent by the vision route; keep them in the same record."""
        with self._lock:
            memory.log_event("telegram", f"panel_fault: {'delivered' if delivered else 'failed'} (automatic)")
            if delivered:
                st = self._load()
                st["sent"]["panel_fault"] = self.clock().isoformat(timespec="seconds")
                self._save(st)

    # ── for the dashboard ────────────────────────────────────────────────────
    def status(self) -> dict:
        s, st = get_settings(), self._load()
        rules = [
            ("morning", "Morning forecast", f"Every day at {_hour(MORNING_HOUR)}"),
            ("decision", "Energy decision",
             f"When SuriaMind switches to store or sell, between {_hour(MORNING_HOUR)} and "
             f"{_hour(min(h for h in QUIET_HOURS if h > MORNING_HOUR))}"),
            ("anomaly", "Low output",
             f"When a panel makes {s.anomaly_drop_threshold:.0f}% less than the sunlight allows "
             "(once a day per panel)"),
            ("daily_report", "Daily report", f"Every day at {_hour(REPORT_HOUR)}"),
            ("panel_fault", "Panel fault (photo)", "Straight after a panel scan finds a fault"),
        ]
        anomaly_last = st["sent"].get("anomaly")
        return {
            "enabled": s.auto_alerts,
            "telegram_enabled": s.telegram_enabled,
            "decision_every_minutes": s.agent_interval_minutes,
            "last_check": self._last_check.isoformat(timespec="seconds") if self._last_check else None,
            "rules": [{"kind": k, "title": t, "when": w,
                       "last_sent": anomaly_last if k == "anomaly" else st["sent"].get(k)}
                      for k, t, w in rules],
        }

    # ── background loop ──────────────────────────────────────────────────────
    async def run_forever(self) -> None:
        log.info("Automatic alerts on: checking every minute, deciding every %d minutes",
                 get_settings().agent_interval_minutes)
        while True:
            try:
                await asyncio.to_thread(self.tick)
            except Exception:  # one bad check (e.g. no internet) must not stop the loop
                log.exception("Automatic check failed; trying again in a minute")
            await asyncio.sleep(CHECK_SECONDS)


autopilot = Autopilot()
