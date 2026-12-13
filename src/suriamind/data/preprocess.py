"""Data preprocessing: clean → merge → split (tabular) and split (images).

Maps to the "Data Preprocessing" phase of the methodology (Chapter 3.5).
"""
from __future__ import annotations

import logging
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from suriamind.config import get_paths, get_settings

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEMO_MARKER = ".demo_data"   # written by scripts/make_demo_data.py, removed by real preprocessing
WEATHER_COLS = ["irradiance_wm2", "temperature_c", "humidity_pct", "rainfall_mm"]


# ─── Loading ───────────────────────────────────────────────────────────────────
def load_kaggle_generation(path: Path, household_kwp: float | None = None) -> pd.DataFrame:
    """Kaggle 'Solar Power Generation Data' (Plant_1_Generation_Data.csv) → hourly.

    The plant has many inverters. We average them per timestamp, resample to
    hourly, then scale so the peak equals a single household system (default
    5 kWp x 0.9). This is the 'simulated single household' from the scope.
    """
    household_kwp = household_kwp or get_settings().household_kwp
    raw = pd.read_csv(path)
    ts = pd.to_datetime(raw["DATE_TIME"], format="%d-%m-%Y %H:%M", errors="coerce")
    if ts.isna().mean() > 0.5:  # different export format
        ts = pd.to_datetime(raw["DATE_TIME"], dayfirst=True, errors="coerce")
    raw = raw.assign(datetime=ts).dropna(subset=["datetime"])
    per_ts = raw.groupby("datetime")["AC_POWER"].mean()
    hourly = per_ts.resample("h").mean().clip(lower=0).rename("ac_power_kw").reset_index()
    peak = hourly["ac_power_kw"].max()
    if peak and peak > 0:
        hourly["ac_power_kw"] = hourly["ac_power_kw"] / peak * household_kwp * 0.9
    return hourly


def load_nasa_power(path: Path) -> pd.DataFrame:
    """Parse a NASA POWER hourly CSV (it has a text header before the table)."""
    lines = Path(path).read_text().splitlines()
    header_idx = next((i for i, ln in enumerate(lines) if ln.startswith("YEAR")), None)
    if header_idx is None:
        raise ValueError("NASA POWER file has no 'YEAR,...' header row — wrong file?")
    df = pd.read_csv(path, skiprows=header_idx)
    df = df.rename(columns={
        "ALLSKY_SFC_SW_DWN": "irradiance_wm2", "T2M": "temperature_c",
        "RH2M": "humidity_pct", "PRECTOTCORR": "rainfall_mm",
        "CLRSKY_SFC_SW_DWN": "clearsky_wm2",
    })
    df["datetime"] = pd.to_datetime(
        {"year": df["YEAR"], "month": df["MO"], "day": df["DY"], "hour": df["HR"]})
    keep = ["datetime", *WEATHER_COLS, "clearsky_wm2"]
    return df[keep]


# ─── Cleaning ──────────────────────────────────────────────────────────────────
def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    """NASA marks missing values as -999 → NaN → linear interpolation."""
    out = df.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].replace(-999.0, np.nan)
    out[num] = out[num].interpolate(method="linear", limit=6, limit_direction="both")
    out = out.dropna(subset=num.tolist()).reset_index(drop=True)
    out["rainfall_mm"] = out["rainfall_mm"].clip(lower=0)
    out["irradiance_wm2"] = out["irradiance_wm2"].clip(lower=0)
    return out


# ─── Merging ───────────────────────────────────────────────────────────────────
def merge_generation_weather(gen: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Inner-join generation and weather on timestamp, then derive cloud_factor."""
    merged = pd.merge(gen, weather, on="datetime", how="inner")
    if merged.empty:
        raise ValueError(
            "Merge produced 0 rows — the date ranges do not overlap.\n"
            f"  generation: {gen['datetime'].min()} → {gen['datetime'].max()}\n"
            f"  weather   : {weather['datetime'].min()} → {weather['datetime'].max()}\n"
            "Re-download NASA POWER for the generation period (Step 4).")
    if "clearsky_wm2" in merged:
        clear = merged["clearsky_wm2"].replace(0, np.nan)
        merged["cloud_factor"] = (1 - (merged["irradiance_wm2"] / clear)).clip(0, 1).fillna(0)
    merged["hour"] = merged["datetime"].dt.hour
    return merged.dropna(subset=["ac_power_kw"]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 split that keeps time order (no shuffling — that would leak the future)."""
    df = df.sort_values("datetime").reset_index(drop=True)
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def dataset_summary(df: pd.DataFrame, train_frac: float = 0.8) -> dict:
    """The numbers a proposal/thesis should quote as 'dataset size'."""
    train, test = chronological_split(df, train_frac)
    return {
        "rows": len(df), "train_rows": len(train), "test_rows": len(test),
        "start": str(df["datetime"].min()), "end": str(df["datetime"].max()),
        "days": int((df["datetime"].max() - df["datetime"].min()).days) + 1,
    }


def build_merged_dataset(kaggle_csv: Path | None = None, nasa_csv: Path | None = None,
                         out_csv: Path | None = None) -> pd.DataFrame:
    """Full tabular pipeline: load → clean → merge → save data/processed/merged_hourly.csv."""
    paths = get_paths()
    paths.ensure()
    kaggle_csv = kaggle_csv or paths.data_raw / "Plant_1_Generation_Data.csv"
    nasa_csv = nasa_csv or paths.data_raw / "nasa_power_raw.csv"
    out_csv = out_csv or paths.data_processed / "merged_hourly.csv"
    for p in (kaggle_csv, nasa_csv):
        if not Path(p).exists():
            raise FileNotFoundError(f"Missing input file: {p}")
    gen = load_kaggle_generation(kaggle_csv)
    weather = clean_weather(load_nasa_power(nasa_csv))
    merged = merge_generation_weather(gen, weather)
    merged.to_csv(out_csv, index=False)
    (Path(out_csv).parent / DEMO_MARKER).unlink(missing_ok=True)  # this file is real data now
    log.info("Saved %d rows → %s", len(merged), out_csv)
    return merged


# ─── Images ────────────────────────────────────────────────────────────────────
def split_image_dataset(src: Path, dst: Path, val_frac: float = 0.2, seed: int = 42) -> dict:
    """Arrange class folders into the train/ + val/ layout YOLOv8-cls expects.

    src/<class>/*.jpg   →   dst/train/<class>/*.jpg  and  dst/val/<class>/*.jpg
    Returns {class: {"train": n, "val": m}}.
    """
    src, dst = Path(src), Path(dst)
    rng = random.Random(seed)
    counts: dict[str, dict[str, int]] = {}
    classes = sorted(d for d in src.iterdir() if d.is_dir() and d.name not in {"train", "val", "test"})
    if not classes:
        raise FileNotFoundError(f"No class folders found in {src}")
    for cls in classes:
        files = sorted(f for f in cls.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        rng.shuffle(files)
        n_val = max(1, int(len(files) * val_frac)) if len(files) > 1 else 0
        parts = {"val": files[:n_val], "train": files[n_val:]}
        for split, items in parts.items():
            target = dst / split / cls.name
            target.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copy2(f, target / f.name)
        counts[cls.name] = {"train": len(parts["train"]), "val": len(parts["val"])}
    log.info("Image split: %s", counts)
    return counts
