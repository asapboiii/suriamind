"""Panel photo upload → YOLOv8 fault diagnosis → optional Telegram photo alert."""
import json
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from suriamind.alerts.notify import notify_cv_fault
from suriamind.api.autopilot import autopilot
from suriamind.api.dashboard_state import dashboard
from suriamind.config import get_paths, get_settings
from suriamind.services import memory
from suriamind.vision.predict import predict

router = APIRouter(prefix="/vision", tags=["vision"])
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MAX_BYTES = 10 * 1024 * 1024


def _send_fault_photo(image_path: str, panel_id: str, result: dict) -> None:
    autopilot.record_photo_alert(notify_cv_fault(image_path, panel_id, result))


@router.get("/evaluation")
def evaluation():
    """The vision model's test results from scripts/05_evaluate.py (validation images it never trained on)."""
    path = get_paths().results / "metrics.json"
    vision = None
    if path.exists():
        try:
            vision = json.loads(path.read_text()).get("vision")
        except ValueError:
            vision = None
    if not vision or not vision.get("confusion_matrix"):
        return {"available": False}
    labels, cm = vision["labels"], vision["confusion_matrix"]
    per_class = []
    for i, label in enumerate(labels):
        actual = sum(cm[i])                           # images that really are this class
        predicted = sum(row[i] for row in cm)          # images the model called this class
        correct = cm[i][i]
        per_class.append({"class": label, "images": actual,
                          "precision": round(correct / predicted, 3) if predicted else None,
                          "recall": round(correct / actual, 3) if actual else None})
    return {"available": True, "method": vision.get("method"), "accuracy": vision["accuracy"],
            "images": vision.get("images", sum(map(sum, cm))), "labels": labels,
            "confusion_matrix": cm, "per_class": per_class,
            "evaluated_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="minutes")}


@router.post("/analyse")
async def analyse(background: BackgroundTasks, panel_id: str = Form(...), file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES or not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "Please upload a JPG, PNG or WEBP image.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")

    paths = get_paths()
    paths.uploads.mkdir(parents=True, exist_ok=True)
    saved = paths.uploads / f"{uuid.uuid4().hex}{suffix}"  # never trust the client's filename
    saved.write_bytes(data)

    try:
        result = predict(saved)
    except Exception as exc:
        raise HTTPException(500, f"Image analysis failed: {exc}") from exc

    result.update(panel_id=panel_id, timestamp=datetime.now().strftime("%I:%M %p"))
    dashboard.data["cv_results"].insert(0, result)
    if result["severity"] == "normal":
        dashboard.add_log("info", f"{panel_id}: photo checked, panel looks clean")
    else:
        dashboard.add_log("anomaly", f"{panel_id}: {result['fault_type'].replace('_', ' ')} found in photo")
    memory.log_event("vision", f"{panel_id}: {result['fault_type']} ({result['method']})")
    if result["severity"] != "normal" and get_settings().telegram_enabled:
        background.add_task(_send_fault_photo, str(saved), panel_id, result)
    return {"status": "success", "result": result}
