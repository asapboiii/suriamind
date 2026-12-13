"""Accuracy and confusion matrix for the vision model on the validation images."""
from __future__ import annotations

from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix

from suriamind.data.preprocess import IMAGE_EXTS
from suriamind.vision.predict import predict


def evaluate_folder(val_dir: Path) -> dict:
    """`val_dir/<class>/*.jpg` → accuracy, labels, confusion matrix, method used."""
    val_dir = Path(val_dir)
    y_true, y_pred, methods = [], [], set()
    for cls_dir in sorted(d for d in val_dir.iterdir() if d.is_dir()):
        for img in sorted(f for f in cls_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS):
            out = predict(img, mark=False)       # only the label is scored
            y_true.append(cls_dir.name)
            y_pred.append(out["fault_type"])
            methods.add(out["method"])
    if not y_true:
        raise FileNotFoundError(f"No images found under {val_dir}")
    labels = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "images": len(y_true),
        "method": "+".join(sorted(methods)),
    }
