import pytest

from suriamind.data.synthetic import make_toy_panel_images
from suriamind.vision.classes import FAULT_CLASSES, describe
from suriamind.vision.evaluate import evaluate_folder
from suriamind.vision.predict import predict


def test_every_class_has_advice():
    for cls in FAULT_CLASSES:
        severity, rec = describe(cls)
        assert severity in {"normal", "warning", "critical"} and rec


def test_predict_without_model_uses_labelled_heuristic(tmp_path):
    make_toy_panel_images(tmp_path, per_class=1)
    out = predict(next((tmp_path / "dust").glob("*.jpg")))
    assert out["method"] == "heuristic"
    assert {"fault_type", "confidence", "severity", "recommendation"} <= out.keys()


def test_predict_missing_file():
    with pytest.raises(FileNotFoundError):
        predict("nope.jpg")


def test_evaluate_folder_returns_confusion_matrix(tmp_path):
    make_toy_panel_images(tmp_path, per_class=2)
    r = evaluate_folder(tmp_path)
    assert r["images"] == 10 and 0 <= r["accuracy"] <= 1
    assert len(r["confusion_matrix"]) == len(r["labels"])
