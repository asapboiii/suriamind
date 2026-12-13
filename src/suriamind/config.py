"""Central configuration: project paths and environment-driven settings.

Every other module imports paths and settings from here, so nothing else
hard-codes a folder name or reads os.environ directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def project_root() -> Path:
    """Project root = the folder that contains `src/`. Override with SURIAMIND_HOME."""
    override = os.getenv("SURIAMIND_HOME")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


load_dotenv(project_root() / ".env")


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def data_raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def data_processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def data_live(self) -> Path:
        return self.root / "data" / "live"

    @property
    def models(self) -> Path:
        return self.root / "artifacts" / "models"

    @property
    def results(self) -> Path:
        return self.root / "artifacts" / "results"

    @property
    def uploads(self) -> Path:
        return self.root / "artifacts" / "uploads"

    @property
    def memory_db(self) -> Path:
        return self.root / "artifacts" / "memory.db"

    @property
    def frontend(self) -> Path:
        return self.root / "frontend"

    def ensure(self) -> None:
        for p in (self.data_raw, self.data_processed, self.data_live,
                  self.models, self.results, self.uploads):
            p.mkdir(parents=True, exist_ok=True)


def get_paths() -> Paths:
    return Paths(project_root())


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str
    telegram_token: str
    telegram_chat_id: str
    latitude: float
    longitude: float
    homeowner_name: str
    panel_count: int
    household_kwp: float
    battery_low_pct: float
    battery_high_pct: float
    sell_price_threshold: float
    anomaly_drop_threshold: float
    agent_interval_minutes: int
    household_daily_kwh: float
    battery_capacity_kwh: float
    import_tariff_rm: float
    export_price_peak_rm: float
    export_price_offpeak_rm: float
    session_secret: str
    cookie_secure: bool
    auto_alerts: bool
    panel_check: bool = True
    panel_min_confidence: float = 50.0

    @property
    def llm_enabled(self) -> bool:
        key = self.deepseek_api_key
        return bool(key) and not key.startswith("your_")

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_token and self.telegram_chat_id) and \
            not self.telegram_token.startswith("your_")


def get_settings() -> Settings:
    """Read settings fresh from the environment (so tests can override them)."""
    e = os.getenv
    return Settings(
        deepseek_api_key=e("DEEPSEEK_API_KEY", ""),
        deepseek_base_url=e("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        deepseek_model=e("DEEPSEEK_MODEL", "deepseek-chat"),
        telegram_token=e("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=e("TELEGRAM_CHAT_ID", ""),
        latitude=float(e("LATITUDE", 3.0738)),
        longitude=float(e("LONGITUDE", 101.5183)),
        homeowner_name=e("HOMEOWNER_NAME", "Ahmad"),
        panel_count=int(e("PANEL_COUNT", 4)),
        household_kwp=float(e("HOUSEHOLD_KWP", 5.0)),
        battery_low_pct=float(e("BATTERY_LOW_PCT", 20)),
        battery_high_pct=float(e("BATTERY_HIGH_PCT", 90)),
        sell_price_threshold=float(e("SELL_PRICE_THRESHOLD", 0.40)),
        anomaly_drop_threshold=float(e("ANOMALY_DROP_THRESHOLD", 15)),
        agent_interval_minutes=int(e("AGENT_INTERVAL_MINUTES", 5)),
        household_daily_kwh=float(e("HOUSEHOLD_DAILY_KWH", 12)),
        battery_capacity_kwh=float(e("BATTERY_CAPACITY_KWH", 10)),
        import_tariff_rm=float(e("IMPORT_TARIFF_RM", 0.40)),
        export_price_peak_rm=float(e("EXPORT_PRICE_PEAK_RM", 0.45)),
        export_price_offpeak_rm=float(e("EXPORT_PRICE_OFFPEAK_RM", 0.30)),
        session_secret=e("SESSION_SECRET", ""),
        cookie_secure=e("COOKIE_SECURE", "false").strip().lower() in {"1", "true", "yes"},
        auto_alerts=e("AUTO_ALERTS", "true").strip().lower() in {"1", "true", "yes"},
        panel_check=e("PANEL_CHECK", "true").strip().lower() in {"1", "true", "yes"},
        panel_min_confidence=float(e("PANEL_MIN_CONFIDENCE", 50)),
    )
