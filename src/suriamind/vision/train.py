"""Train the YOLOv8 classifier on the labelled panel-fault images (Chapter 3.6.3).

Expected input layout (after data.preprocess.split_image_dataset):
    data/processed/panel_images/train/<class>/*.jpg
    data/processed/panel_images/val/<class>/*.jpg
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

from suriamind.config import get_paths
from suriamind.models import store
from suriamind.vision.predict import VISION_MODEL_FILE

log = logging.getLogger(__name__)


def train(dataset_dir: Path | None = None, epochs: int = 30, imgsz: int = 224,
          batch: int = 16, base_model: str = "yolov8n-cls.pt") -> Path:
    from ultralytics import YOLO  # heavy import, only needed for training

    paths = get_paths()
    dataset_dir = Path(dataset_dir or paths.data_processed / "panel_images")
    if not (dataset_dir / "train").exists():
        raise FileNotFoundError(
            f"{dataset_dir}/train not found — run scripts/02_preprocess.py first")

    model = YOLO(base_model)  # nano classifier: fast and fine for an FYP
    model.train(data=str(dataset_dir), epochs=epochs, imgsz=imgsz, batch=batch,
                project=str(paths.results / "vision"), name="panel_fault", exist_ok=True)

    best = paths.results / "vision" / "panel_fault" / "weights" / "best.pt"
    if not best.exists():
        raise RuntimeError(f"Training finished but {best} was not produced")
    target = store.model_path(VISION_MODEL_FILE)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    log.info("Saved vision model → %s", target)
    return target
