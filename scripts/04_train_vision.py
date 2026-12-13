"""Step 7 — train the YOLOv8 panel-fault classifier.

    python scripts/04_train_vision.py --epochs 30

Needs: scripts/02_preprocess.py images (creates the train/val folders).
First run downloads the small pretrained yolov8n-cls weights.
"""
import argparse

from suriamind.logging_config import setup_logging
from suriamind.vision.train import train


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    print("Saved:", train(epochs=a.epochs, imgsz=a.imgsz, batch=a.batch))


if __name__ == "__main__":
    main()
