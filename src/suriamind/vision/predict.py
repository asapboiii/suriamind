"""Classify one panel photo.

Uses the trained YOLOv8 classifier when available. Before training (or if
ultralytics is not installed) a transparent colour/brightness heuristic is used
and the result is labelled `method="heuristic"` so it is never mistaken for a
model prediction.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from suriamind.config import get_settings
from suriamind.models import store
from suriamind.vision import panel_check
from suriamind.vision.classes import describe
from suriamind.vision.locate import locate

log = logging.getLogger(__name__)

VISION_MODEL_FILE = "panel_fault.pt"


@lru_cache(maxsize=1)
def _load_yolo(path: str):
    from ultralytics import YOLO

    return YOLO(path)


def heuristic_predict(image_path: str | Path) -> dict:
    """Demo-only fallback — brightness and colour rules, not machine learning."""
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img.resize((224, 224)), dtype=np.float32)
    brightness = float(arr.mean())
    r, b = float(arr[..., 0].mean()), float(arr[..., 2].mean())
    if brightness < 60:
        fault = "shading"
    elif r > b + 25 and brightness < 130:
        fault = "dust"
    elif float(arr.std()) > 70:
        fault = "physical_damage"
    elif float((arr > 200).mean()) > 0.15:
        fault = "bird_droppings"
    else:
        fault = "clean"
    severity, rec = describe(fault)
    return {"fault_type": fault, "confidence": None, "severity": severity,
            "recommendation": rec, "method": "heuristic"}


def predict(image_path: str | Path, mark: bool = True, check: bool = True) -> dict:
    """Return fault_type, confidence (%), severity, recommendation, method, and where to mark it.

    `regions` are boxes (x, y, w, h as fractions of the photo) and `region_method` says how
    they were found: "spots" (each bird dropping), "attention" (where the model looked) or
    "none". See vision/locate.py. `mark=False` skips this (used when scoring the test set).

    `is_panel` is False when the photo doesn't look like a solar panel (vision/panel_check.py);
    then `fault_type` is "not_panel" and nothing is marked. `check=False` skips that check.
    """
    image_path = str(image_path)
    if not Path(image_path).exists():
        raise FileNotFoundError(image_path)
    if not store.exists(VISION_MODEL_FILE):
        return _with_regions(heuristic_predict(image_path), image_path, None, mark, check)
    try:
        model = _load_yolo(str(store.model_path(VISION_MODEL_FILE)))
        res = model(image_path, verbose=False)[0]
        idx = int(res.probs.top1)
        fault = res.names[idx]  # class names come from the model, not a hard-coded order
        severity, rec = describe(fault)
        scores = [float(p) for p in res.probs.data.tolist()]
        probabilities = sorted(
            ({"class": res.names[i], "pct": round(p * 100, 1)} for i, p in enumerate(scores)),
            key=lambda r: r["pct"], reverse=True)
        out = {"fault_type": fault, "confidence": round(float(res.probs.top1conf) * 100, 1),
               "severity": severity, "recommendation": rec, "method": "yolov8",
               "probabilities": probabilities}
    except Exception as exc:
        log.warning("YOLOv8 unavailable (%s) — falling back to heuristic", exc)
        return _with_regions(heuristic_predict(image_path), image_path, None, mark, check)

    def score(images):            # the model's probability for its answer, for each image
        return [float(r.probs.data.tolist()[idx]) for r in model(images, verbose=False)]

    return _with_regions(out, image_path, score, mark, check)


def _with_regions(result: dict, image_path: str, score, mark: bool = True, check: bool = True) -> dict:
    settings = get_settings()
    if check and settings.panel_check:
        verdict = panel_check.check(image_path, result["fault_type"], result.get("confidence"),
                                    result["method"], settings.panel_min_confidence)
        if not verdict["is_panel"]:
            severity, rec = describe(panel_check.NOT_PANEL)
            return {**result, "fault_type": panel_check.NOT_PANEL, "model_answer": result["fault_type"],
                    "severity": severity, "recommendation": rec, "is_panel": False,
                    "not_panel_reason": verdict["reason"], "regions": [], "region_method": "none"}
    found = locate(image_path, result["fault_type"], score) if mark else {"method": "none", "regions": []}
    return {**result, "is_panel": True, "regions": found["regions"], "region_method": found["method"]}
