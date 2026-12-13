"""Is this photo a solar panel at all? Stops SuriaMind diagnosing a cat or a rubbish pile.

The YOLOv8 model only knows panel classes (clean, dust, bird droppings, ...), so it always
picks one of them, even for a photo of something else. Two checks guard against that:

1. **Looks like a panel (image processing, OpenCV).** Panels are covered in long straight
   lines (cell grid, frames) that run in two main directions, and their colours are muted
   (dark blue or black cells, grey frames). Rubbish piles, people, animals and food have few
   long lines pointing every way, and are often colourful.
2. **The model is sure.** A very low confidence means the photo matched no class well.

A photo is refused when either check fails. The model's confidence alone is not enough:
classifiers are often very sure about photos unlike anything they were trained on (a test
model gave 100% "bird droppings" to a horse). A model trained with a `not_panel` class is the
strongest check of all: its answer is used directly. Turn the whole check off with
PANEL_CHECK=false; scripts/05_evaluate.py reports how many real panel photos it would refuse.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

NOT_PANEL = "not_panel"
MIN_LINES = 15             # fewer long straight lines than this: no panel grid in the photo
MIN_PARALLEL = 0.6         # share of long lines in the two main directions
COLOURFUL = 45.0           # Hasler & Süsstrunk (2003) colourfulness: above this is "very colourful"
COLOURFUL_PARALLEL = 0.75  # a very colourful photo needs a clearer grid than this


def measure(image: np.ndarray) -> dict:
    """Long-line count, how parallel those lines are, and colourfulness (on a 640 px copy)."""
    import cv2

    h, w = image.shape[:2]
    scale = 640 / max(h, w)
    img = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(grey, (3, 3), 0), 50, 150)
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, 60, minLineLength=int(0.12 * max(h, w)), maxLineGap=6)
    segs = np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(float)
    angles = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    counts = np.histogram(angles, bins=18, range=(0, 180))[0]
    parallel = float(np.sort(counts)[-2:].sum() / len(segs)) if len(segs) else 0.0
    b, g, r = (img[..., i].astype(float) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    colour = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    return {"lines": int(len(segs)), "parallel": round(parallel, 2), "colourfulness": round(colour, 1)}


def looks_like_panel(m: dict) -> bool:
    if m["lines"] < MIN_LINES or m["parallel"] < MIN_PARALLEL:
        return False
    return not (m["colourfulness"] > COLOURFUL and m["parallel"] < COLOURFUL_PARALLEL)


def check(image_path: str | Path, fault: str, confidence: float | None, method: str,
          min_confidence: float) -> dict:
    """{"is_panel": bool, "reason": str, "measures": {...}}. Never raises: if the photo can't be
    measured, the model's answer decides."""
    if fault == NOT_PANEL:
        return {"is_panel": False, "reason": "model", "measures": {}}
    if method == "yolov8" and confidence is not None and confidence < min_confidence:
        return {"is_panel": False, "reason": "unsure", "measures": {}}
    try:
        import cv2

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        m = measure(image) if image is not None else None
    except Exception:
        m = None
    if m is None or looks_like_panel(m):
        return {"is_panel": True, "reason": "", "measures": m or {}}
    return {"is_panel": False, "reason": "not panel-like", "measures": m}
