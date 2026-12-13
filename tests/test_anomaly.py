from suriamind.data.preprocess import chronological_split
from suriamind.data.synthetic import inject_faults, make_synthetic_hourly
from suriamind.models import anomaly

HEALTHY = dict(irradiance_wm2=800, temperature_c=32, humidity_pct=70, ac_power_kw=3.1, cloud_factor=0.2)


def _trained():
    train, test = chronological_split(make_synthetic_hourly(60))
    return anomaly.train(train), test


def test_detects_injected_faults():
    model, test = _trained()
    m = anomaly.evaluate(model, inject_faults(test, 0.08))
    assert m["recall"] >= 0.7 and m["f1"] >= 0.5, m


def test_single_reading_healthy_vs_faulty():
    model, _ = _trained()
    assert not anomaly.detect(model, HEALTHY)["is_anomaly"]
    faulty = anomaly.detect(model, {**HEALTHY, "ac_power_kw": 1.0})
    assert faulty["is_anomaly"] and faulty["severity"] in {"warning", "critical"}


def test_save_and_load_roundtrip():
    model, _ = _trained()
    anomaly.save(model)
    loaded = anomaly.load()
    assert anomaly.detect(loaded, HEALTHY) == anomaly.detect(model, HEALTHY)


def test_perf_ratio_feature():
    import pandas as pd
    df = anomaly.add_features(pd.DataFrame([{**HEALTHY}]), kwp=5.0)
    assert 0.7 < df["perf_ratio"].iloc[0] < 0.9


def test_model_trained_on_old_inputs_is_rejected():
    import pandas as pd
    from sklearn.ensemble import IsolationForest
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    old_cols = ["irradiance_wm2", "temperature_c", "humidity_pct", "ac_power_kw",
                "cloud_factor", "perf_ratio"]
    X = pd.DataFrame([[800, 30, 70, 3, 0.2, 0.8]] * 20, columns=old_cols)
    old = Pipeline([("s", StandardScaler()), ("f", IsolationForest(random_state=0))]).fit(X)
    anomaly.save(old)
    assert anomaly.load() is None
    from suriamind.services.anomaly import check_reading
    assert check_reading({**HEALTHY})["method"] == "rule"      # safe fallback, no crash
