"""Panel scan results: every class's score from YOLOv8, and the model's test results."""
import json
from types import SimpleNamespace

from PIL import Image

from suriamind.vision import predict as vp


class FakeProbs:
    def __init__(self, values):
        self.values = values
        self.top1 = max(range(len(values)), key=values.__getitem__)
        self.top1conf = values[self.top1]
        self.data = SimpleNamespace(tolist=lambda: list(values))


def fake_model(values, names):
    return lambda path, verbose=False: [SimpleNamespace(probs=FakeProbs(values), names=names)]


def test_prediction_lists_every_class_best_first(isolated_env, monkeypatch, tmp_path):
    img = tmp_path / "p.png"
    Image.new("RGB", (32, 32), "white").save(img)
    names = {0: "bird_droppings", 1: "clean", 2: "dust"}
    monkeypatch.setattr(vp.store, "exists", lambda f: True)
    monkeypatch.setattr(vp, "_load_yolo", lambda path: fake_model([0.995, 0.003, 0.002], names))
    r = vp.predict(img)
    assert r["method"] == "yolov8" and r["fault_type"] == "bird_droppings" and r["confidence"] == 99.5
    assert r["probabilities"] == [{"class": "bird_droppings", "pct": 99.5},
                                  {"class": "clean", "pct": 0.3}, {"class": "dust", "pct": 0.2}]


def test_heuristic_has_no_scores(isolated_env, tmp_path):
    img = tmp_path / "p.png"
    Image.new("RGB", (32, 32), "white").save(img)
    assert "probabilities" not in vp.predict(img)          # no trained model: nothing to show


def test_evaluation_not_run_yet(signed_in_client):
    assert signed_in_client.get("/vision/evaluation").json() == {"available": False}


def test_evaluation_reports_accuracy_precision_recall(signed_in_client, isolated_env):
    results = isolated_env / "artifacts" / "results"
    results.mkdir(parents=True, exist_ok=True)
    # rows = actual class, columns = predicted class
    (results / "metrics.json").write_text(json.dumps({"vision": {
        "accuracy": 0.9, "labels": ["bird_droppings", "clean"], "images": 20, "method": "yolov8",
        "confusion_matrix": [[9, 1], [1, 9]]}}))
    d = signed_in_client.get("/vision/evaluation").json()
    assert d["available"] and d["accuracy"] == 0.9 and d["images"] == 20 and d["method"] == "yolov8"
    assert d["per_class"] == [{"class": "bird_droppings", "images": 10, "precision": 0.9, "recall": 0.9},
                              {"class": "clean", "images": 10, "precision": 0.9, "recall": 0.9}]


def test_evaluation_handles_a_class_never_predicted(signed_in_client, isolated_env):
    results = isolated_env / "artifacts" / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "metrics.json").write_text(json.dumps({"vision": {
        "accuracy": 0.5, "labels": ["dust", "shading"], "images": 4, "method": "yolov8",
        "confusion_matrix": [[2, 0], [2, 0]]}}))
    rows = {r["class"]: r for r in signed_in_client.get("/vision/evaluation").json()["per_class"]}
    assert rows["shading"] == {"class": "shading", "images": 2, "precision": None, "recall": 0.0}
    assert rows["dust"]["precision"] == 0.5 and rows["dust"]["recall"] == 1.0


def test_evaluation_needs_sign_in(isolated_env):
    from fastapi.testclient import TestClient

    from suriamind.api.main import create_app
    assert TestClient(create_app()).get("/vision/evaluation").status_code == 401
