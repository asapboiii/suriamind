"""Panel scan results: every class's score from YOLOv8."""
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
    r = vp.predict(img, check=False)                    # a blank test image: skip the panel check
    assert r["method"] == "yolov8" and r["fault_type"] == "bird_droppings" and r["confidence"] == 99.5
    assert r["probabilities"] == [{"class": "bird_droppings", "pct": 99.5},
                                  {"class": "clean", "pct": 0.3}, {"class": "dust", "pct": 0.2}]


def test_heuristic_has_no_scores(isolated_env, tmp_path):
    img = tmp_path / "p.png"
    Image.new("RGB", (32, 32), "white").save(img)
    assert "probabilities" not in vp.predict(img)          # no trained model: nothing to show
