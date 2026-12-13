"""Tiny helper for saving and loading trained models under artifacts/models/."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from suriamind.config import get_paths


def model_path(filename: str) -> Path:
    return get_paths().models / filename


def exists(filename: str) -> bool:
    return model_path(filename).exists()


def save_joblib(obj: Any, filename: str) -> Path:
    path = model_path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_joblib(filename: str) -> Any | None:
    path = model_path(filename)
    return joblib.load(path) if path.exists() else None
