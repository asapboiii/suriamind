import pytest

pytest.importorskip("prophet")

from suriamind.data.synthetic import make_synthetic_hourly  # noqa: E402
from suriamind.models import forecasting  # noqa: E402


def test_prophet_trains_and_beats_naive_baseline():
    df = make_synthetic_hourly(40)
    model, metrics = forecasting.train(df)
    assert metrics["mae_kw"] < metrics["baseline_naive_24h_mae_kw"]
    assert metrics["rmse_kw"] >= metrics["mae_kw"]


def test_save_load_and_forecast_shape():
    df = make_synthetic_hourly(30)
    model, _ = forecasting.train(df)
    forecasting.save(model)
    loaded = forecasting.load()
    out = forecasting.forecast(loaded, df.tail(24))
    assert len(out) == 24 and (out["forecast_kw"] >= 0).all()


def test_load_returns_none_when_untrained():
    assert forecasting.load() is None


def test_no_output_at_night_and_no_drift_years_later():
    import pandas as pd
    df = make_synthetic_hourly(30)
    model, _ = forecasting.train(df)
    later = df.tail(48).copy()
    later["datetime"] = later["datetime"] + pd.DateOffset(years=6)   # forecasting in a later year
    out = forecasting.forecast(model, later)
    night = later["irradiance_wm2"].to_numpy() < 1
    assert (out["forecast_kw"].to_numpy()[night] == 0).all()
    recent = forecasting.forecast(model, df.tail(48))
    # same weather → about the same forecast, even 6 years later (flat trend)
    assert abs(out["forecast_kw"].sum() - recent["forecast_kw"].sum()) < 0.05 * recent["forecast_kw"].sum()


def test_forecast_stays_physical_on_differently_shaped_weather():
    """Train on one weather pattern, forecast another (as live Open-Meteo data will be).
    A 5 kWp system can never produce much more than 5 kW."""
    from suriamind.services.weather import fallback_forecast
    df = make_synthetic_hourly(40)
    sun = df["irradiance_wm2"] / df["irradiance_wm2"].max()
    df["temperature_c"] = 26 + 6 * sun        # in real data, heat and humidity follow the sun
    df["humidity_pct"] = 88 - 25 * sun        # (strongly collinear with sunlight)
    model, _ = forecasting.train(df)
    for days in (1, 3):
        out = forecasting.forecast(model, fallback_forecast(days))
        assert out["forecast_kw"].max() <= 5.5, out["forecast_kw"].max()
        assert out["forecast_kw"].max() > 0.5


def test_regressors_exclude_collinear_and_mismatched_inputs():
    assert forecasting.REGRESSORS == ["irradiance_wm2", "temperature_c"]


def test_forecast_model_with_old_inputs_is_rejected():
    df = make_synthetic_hourly(20)
    saved = list(forecasting.REGRESSORS)
    try:
        forecasting.REGRESSORS[:] = saved + ["humidity_pct"]
        model, _ = forecasting.train(df)
        forecasting.save(model)
    finally:
        forecasting.REGRESSORS[:] = saved
    assert forecasting.load() is None
