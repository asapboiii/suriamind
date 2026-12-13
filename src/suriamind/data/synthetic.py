"""Synthetic data for demos, smoke tests and anomaly-detection evaluation.

Real generation data has no fault labels, so to measure precision/recall/F1
for the anomaly model we INJECT known faults into held-out data and check
whether the model finds them. This is a standard, defensible evaluation trick;
state clearly in the thesis that the faults are injected.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_hourly(days: int = 60, seed: int = 0, start: str = "2024-01-01",
                          kwp: float = 5.0) -> pd.DataFrame:
    """Hourly weather + AC power for a tropical site (same columns as merged_hourly.csv)."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=days * 24, freq="h")
    hour = times.hour.to_numpy()
    sun = np.clip(np.sin((hour - 7) / 12 * np.pi), 0, None)

    cloud = np.empty(days * 24)
    cloud[0] = 0.4
    for i in range(1, len(cloud)):  # slowly varying cloud cover
        cloud[i] = np.clip(0.9 * cloud[i - 1] + rng.normal(0.05, 0.12), 0, 1)

    irradiance = 1000 * sun * (1 - 0.75 * cloud)
    temp = 26 + 6 * sun + rng.normal(0, 0.6, len(times))
    humidity = np.clip(92 - 25 * sun + 10 * cloud + rng.normal(0, 3, len(times)), 40, 100)
    rain = np.where((cloud > 0.8) & (rng.random(len(times)) < 0.5), rng.gamma(2, 1.5, len(times)), 0)
    power = irradiance / 1000 * kwp * 0.8 * (1 - 0.0035 * (temp - 25))
    power = np.clip(power + rng.normal(0, 0.05, len(times)) * (sun > 0), 0, None)

    return pd.DataFrame({
        "datetime": times, "ac_power_kw": power, "irradiance_wm2": irradiance,
        "temperature_c": temp, "humidity_pct": humidity, "rainfall_mm": rain,
        "cloud_factor": cloud, "hour": hour,
    })


def inject_faults(df: pd.DataFrame, fraction: float = 0.05, seed: int = 1,
                  min_drop: float = 0.4, max_drop: float = 0.8) -> pd.DataFrame:
    """Copy of df where a fraction of daytime rows lose 40–80 % output; adds `is_fault`."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["is_fault"] = 0
    daytime = np.flatnonzero(out["irradiance_wm2"].to_numpy() > 100)
    n = max(1, int(len(daytime) * fraction))
    chosen = rng.choice(daytime, size=n, replace=False)
    drops = rng.uniform(min_drop, max_drop, size=n)
    out.loc[out.index[chosen], "ac_power_kw"] *= (1 - drops)
    out.loc[out.index[chosen], "is_fault"] = 1
    return out


def make_toy_panel_images(dst: Path, per_class: int = 12, size: int = 128, seed: int = 0) -> Path:
    """Tiny fake 'panel photos' (one folder per class) for smoke-testing the image
    pipeline without Kaggle. NOT for real training or any reported result."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    dst = Path(dst)
    for cls in ["clean", "dust", "bird_droppings", "physical_damage", "shading"]:
        folder = dst / cls
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            base = np.full((size, size, 3), (30, 60, 120), dtype=np.uint8)
            if cls == "dust":
                base = (base * 0.5 + np.array([120, 90, 60]) * 0.5).astype(np.uint8)
            if cls == "shading":
                base = (base * 0.25).astype(np.uint8)
            img = Image.fromarray(base)
            d = ImageDraw.Draw(img)
            for k in range(0, size, 32):  # cell grid
                d.line([(k, 0), (k, size)], fill=(200, 200, 220), width=1)
                d.line([(0, k), (size, k)], fill=(200, 200, 220), width=1)
            if cls == "bird_droppings":
                for _ in range(3):
                    x, y = rng.integers(10, size - 25, 2)
                    d.ellipse([x, y, x + 20, y + 16], fill=(245, 245, 245))
            if cls == "physical_damage":
                x0, x1 = rng.integers(0, size, 2)
                d.line([(x0, 0), (x1, size)], fill=(255, 255, 255), width=3)
            img.save(folder / f"{cls}_{i:03d}.jpg")
    return dst
