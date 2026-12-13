"""Shared anomaly service: Isolation Forest if trained, otherwise a simple rule."""
from __future__ import annotations

from functools import lru_cache

from suriamind.config import get_settings
from suriamind.models import anomaly as anomaly_model
from suriamind.models import store
from suriamind.services.weather import estimate_pv_kw


@lru_cache(maxsize=2)
def _load_cached(mtime: float):
    return anomaly_model.load()


def get_model():
    path = store.model_path(anomaly_model.MODEL_FILE)
    return _load_cached(path.stat().st_mtime) if path.exists() else None


def rule_based_check(reading: dict) -> dict:
    """Fallback: flag output more than ANOMALY_DROP_THRESHOLD % below the physical estimate."""
    expected = estimate_pv_kw(reading["irradiance_wm2"])
    actual = float(reading["ac_power_kw"])
    drop = (expected - actual) / expected * 100 if expected > 0.1 else 0.0
    limit = get_settings().anomaly_drop_threshold
    is_anomaly = drop > limit
    severity = "critical" if drop > 2 * limit else "warning" if is_anomaly else "normal"
    return {"is_anomaly": is_anomaly, "severity": severity, "drop_pct": round(drop, 1),
            "method": "rule"}


def check_reading(reading: dict) -> dict:
    """reading needs: irradiance_wm2, temperature_c, humidity_pct, ac_power_kw."""
    model = get_model()
    if model is None:
        return rule_based_check(reading)
    result = anomaly_model.detect(model, reading)
    result["method"] = "isolation-forest"
    return result
