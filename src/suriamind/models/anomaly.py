"""Output-based anomaly detection with Isolation Forest.

Unsupervised, so no labelled fault data is needed to train (Chapter 3.6.2).
A reading is anomalous when output is unusual *for the weather it happened in*.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from suriamind.config import get_settings
from suriamind.models import store

log = logging.getLogger(__name__)

MODEL_FILE = "anomaly_model.joblib"
# No cloud_factor: in training it is derived from NASA clear-sky data, but live it would
# be Open-Meteo cloud cover — the same name for two different quantities.
BASE_FEATURES = ["irradiance_wm2", "temperature_c", "humidity_pct", "ac_power_kw"]
FEATURES = [*BASE_FEATURES, "perf_ratio"]
DAYLIGHT_WM2 = 50  # ignore night/dawn rows (output is ~0 for a normal reason)


def add_features(df: pd.DataFrame, kwp: float | None = None) -> pd.DataFrame:
    """Add `perf_ratio` = actual output / output expected from irradiance alone.

    Performance ratio is the standard PV health indicator: it stays near a
    constant (~0.8) for a healthy array whatever the weather, and drops when
    panels are dirty, shaded or damaged. Giving it to the model makes faults
    much easier to isolate than raw power alone.
    """
    kwp = kwp or get_settings().household_kwp
    out = df.copy()
    expected = (out["irradiance_wm2"] / 1000.0 * kwp).replace(0, np.nan)
    out["perf_ratio"] = (out["ac_power_kw"] / expected).clip(0, 1.5).fillna(0)
    return out


def _daytime(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["irradiance_wm2"] > DAYLIGHT_WM2]


def train(df: pd.DataFrame, contamination: float = 0.05, seed: int = 42) -> Pipeline:
    X = _daytime(add_features(df))[FEATURES].dropna()
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)),
    ])
    pipe.fit(X)
    log.info("Isolation Forest trained on %d daytime rows", len(X))
    return pipe


def detect(pipe: Pipeline, reading: dict) -> dict:
    """Score one reading. `reading` needs the BASE_FEATURES keys."""
    X = add_features(pd.DataFrame([reading]))[FEATURES]
    score = float(pipe.decision_function(X)[0])      # < 0 → more anomalous
    is_anomaly = bool(pipe.predict(X)[0] == -1)
    if not is_anomaly:
        severity = "normal"
    elif score < -0.10:
        severity = "critical"
    else:
        severity = "warning"
    return {"is_anomaly": is_anomaly, "score": round(score, 4), "severity": severity}


def evaluate(pipe: Pipeline, labelled: pd.DataFrame) -> dict:
    """Precision / recall / F1 on daytime rows. `labelled` needs an `is_fault` column
    (use data.synthetic.inject_faults to create one)."""
    d = _daytime(add_features(labelled)).dropna(subset=FEATURES)
    y_true = d["is_fault"].to_numpy()
    y_pred = (pipe.predict(d[FEATURES]) == -1).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "rows": int(len(d)), "faults": int(y_true.sum()),
    }


def save(pipe: Pipeline) -> str:
    return str(store.save_joblib(pipe, MODEL_FILE))


def load() -> Pipeline | None:
    """Load the saved model, or None if it is missing or was trained by older code."""
    pipe = store.load_joblib(MODEL_FILE)
    if pipe is not None and list(getattr(pipe, "feature_names_in_", FEATURES)) != FEATURES:
        log.warning("The saved anomaly model uses old inputs — run scripts/03_train_models.py "
                    "again. Using the simple rule until then.")
        return None
    return pipe
