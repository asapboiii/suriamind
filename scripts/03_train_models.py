"""Step 6 — train Prophet (forecasting) and Isolation Forest (anomaly detection).

    python scripts/03_train_models.py
"""
import json

import pandas as pd

from suriamind.config import get_paths
from suriamind.data.preprocess import chronological_split
from suriamind.data.synthetic import inject_faults
from suriamind.logging_config import setup_logging
from suriamind.models import anomaly, forecasting


def main() -> None:
    setup_logging()
    paths = get_paths()
    csv = paths.data_processed / "merged_hourly.csv"
    if not csv.exists():
        raise SystemExit(f"{csv} not found — run scripts/02_preprocess.py (or make_demo_data.py) first")
    df = pd.read_csv(csv, parse_dates=["datetime"])

    print("\n[1/2] Prophet forecasting")
    prophet_model, forecast_metrics = forecasting.train(df)
    forecasting.save(prophet_model)

    print("[2/2] Isolation Forest anomaly detection")
    train_df, test_df = chronological_split(df)
    iforest = anomaly.train(train_df)
    anomaly.save(iforest)
    # Real data has no fault labels, so faults are INJECTED into the held-out 20 %.
    anomaly_metrics = anomaly.evaluate(iforest, inject_faults(test_df, fraction=0.05))
    anomaly_metrics["note"] = "faults injected into test split (40-80% output loss)"

    results = {"forecasting": forecast_metrics, "anomaly_detection": anomaly_metrics}
    (paths.results / "metrics_models.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
