"""Solar generation forecasting with Prophet (24–72 h ahead).

Prophet is used because it handles daily/weekly seasonality, tolerates gaps,
and accepts weather as external regressors (see Chapter 3.6.1).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from suriamind.data.preprocess import chronological_split
from suriamind.models import store

log = logging.getLogger(__name__)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

MODEL_FILE = "prophet_model.json"
# Sunlight drives output; heat slightly lowers panel efficiency. Humidity, rain and
# cloud are deliberately NOT inputs: their effect already shows in the measured
# sunlight, and because they all move with the time of day, adding them makes the
# coefficients unstable (multicollinearity) and the forecast can explode on new weather.
REGRESSORS = ["irradiance_wm2", "temperature_c"]
REGRESSOR_PRIOR_SCALE = 0.5  # regularisation: keeps coefficients small and stable


def _frame(df: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
    out = df[["datetime", *REGRESSORS]].rename(columns={"datetime": "ds"}).copy()
    if with_target:
        out["y"] = df["ac_power_kw"].clip(lower=0).to_numpy()
    return out


NIGHT_WM2 = 1.0  # no sunlight → no solar output, whatever the model says


def predict_kw(model, df: pd.DataFrame) -> np.ndarray:
    """Model prediction in kW, made physically valid: never negative, zero without sunlight."""
    yhat = model.predict(_frame(df, with_target=False))["yhat"].to_numpy()
    yhat = np.clip(yhat, 0, None)
    yhat[df["irradiance_wm2"].to_numpy() < NIGHT_WM2] = 0.0
    return yhat


def evaluate(model, test_df: pd.DataFrame) -> dict:
    """MAE and RMSE (kW) on held-out rows."""
    pred = predict_kw(model, test_df)
    actual = test_df["ac_power_kw"].clip(lower=0).to_numpy()
    err = actual - pred
    return {"mae_kw": float(np.abs(err).mean()), "rmse_kw": float(np.sqrt((err ** 2).mean())),
            "test_rows": int(len(test_df))}


def naive_baseline_mae(df: pd.DataFrame, train_frac: float = 0.8) -> float:
    """'Same hour yesterday' baseline — the bar Prophet has to beat."""
    d = df.sort_values("datetime").reset_index(drop=True)
    d["naive"] = d["ac_power_kw"].shift(24)
    test = d.iloc[int(len(d) * train_frac):].dropna(subset=["naive"])
    return float((test["ac_power_kw"] - test["naive"]).abs().mean())


def train(df: pd.DataFrame, train_frac: float = 0.8):
    """Fit on the first 80 %, evaluate on the last 20 %. Returns (model, metrics)."""
    from prophet import Prophet  # imported lazily: heavy dependency

    train_df, test_df = chronological_split(df, train_frac)
    span_days = (train_df["datetime"].max() - train_df["datetime"].min()).days + 1
    # growth="flat": solar output has no long-term trend over weeks of data. A linear
    # trend learned on 2020 data would drift when the model forecasts years later.
    # No weekly seasonality: the sun does not know what day of the week it is.
    model = Prophet(
        growth="flat",
        daily_seasonality=True,
        weekly_seasonality=False,
        yearly_seasonality=span_days >= 365,
    )
    for reg in REGRESSORS:
        model.add_regressor(reg, prior_scale=REGRESSOR_PRIOR_SCALE, standardize=True)
    model.fit(_frame(train_df))

    metrics = evaluate(model, test_df)
    metrics["baseline_naive_24h_mae_kw"] = naive_baseline_mae(df, train_frac)
    metrics["train_rows"] = int(len(train_df))
    log.info("Prophet  MAE=%.3f kW  RMSE=%.3f kW  (naive-24h MAE=%.3f)",
             metrics["mae_kw"], metrics["rmse_kw"], metrics["baseline_naive_24h_mae_kw"])
    return model, metrics


def save(model) -> str:
    from prophet.serialize import model_to_json

    path = store.model_path(MODEL_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model_to_json(model))
    return str(path)


def load():
    """Load the saved model, or None if it is missing or was trained by older code."""
    if not store.exists(MODEL_FILE):
        return None
    from prophet.serialize import model_from_json

    model = model_from_json(store.model_path(MODEL_FILE).read_text())
    if sorted(model.extra_regressors) != sorted(REGRESSORS):
        log.warning("The saved forecast model uses old inputs %s — run scripts/03_train_models.py "
                    "again. Using the physics estimate until then.", sorted(model.extra_regressors))
        return None
    return model


def forecast(model, weather: pd.DataFrame) -> pd.DataFrame:
    """Predict kW for each hour in `weather` (needs the REGRESSORS columns)."""
    return pd.DataFrame({
        "datetime": pd.to_datetime(weather["datetime"]).to_numpy(),
        "forecast_kw": np.round(predict_kw(model, weather), 3),
    })
