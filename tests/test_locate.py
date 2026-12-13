"""Marking faults on the photo: a box on each bird dropping, or where the model looked."""
import json

import cv2
import numpy as np

from suriamind.alerts import notify
from suriamind.vision import locate as L
from suriamind.vision import predict as vp


def panel(drops=(), size=(600, 800)):
    """A dark-blue panel with bright grid lines and frames; white splashes at `drops` (x, y)."""
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (95, 70, 50)
    for x in range(0, w, w // 10):
        cv2.line(img, (x, 0), (x + 12, h), (205, 205, 200), 2)
    for y in range(0, h, h // 14):
        cv2.line(img, (0, y), (w, y + 6), (170, 170, 165), 1)
    cv2.line(img, (0, h // 2), (w, h // 2), (225, 228, 225), 18)
    for cx, cy in drops:
        for dx, dy, a, b in ((0, 0, 14, 9), (12, 6, 7, 5), (-9, 8, 6, 4)):
            cv2.ellipse(img, (cx + dx, cy + dy), (a, b), 20, 0, 360, (238, 240, 240), -1)
    rng = np.random.default_rng(0)
    return np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)


def inside(box, x, y, size=(600, 800)):
    h, w = size
    return box["x"] * w <= x <= (box["x"] + box["w"]) * w and box["y"] * h <= y <= (box["y"] + box["h"]) * h


def test_each_dropping_gets_its_own_box_and_grid_lines_get_none():
    drops = [(210, 120), (530, 410), (640, 190)]
    boxes = L.find_spots(panel(drops))
    assert len(boxes) == 3
    for x, y in drops:
        assert sum(inside(b, x, y) for b in boxes) == 1
    assert all(b["label"] == "Bird dropping" and 0 <= b["x"] <= 1 and 0 < b["w"] < 0.2 for b in boxes)


def test_clean_panel_has_no_boxes():
    assert L.find_spots(panel()) == []


def test_locate_uses_spots_for_bird_droppings(tmp_path):
    f = tmp_path / "p.png"
    cv2.imwrite(str(f), panel([(300, 150)]))
    r = L.locate(f, "bird_droppings")
    assert r["method"] == "spots" and len(r["regions"]) == 1
    assert L.locate(f, "clean") == {"method": "none", "regions": []}


def test_attention_marks_the_square_the_model_needs():
    img = panel()
    img[0:100, 0:133] = (0, 0, 255)                     # the model "looks" at this red corner

    def score(images):
        return [0.9 if (im[0:100, 0:133] == (0, 0, 255)).all(axis=2).mean() > 0.5 else 0.2 for im in images]

    regions = L.attention_regions(img, score, "Dust (model focus)")
    assert len(regions) == 1
    assert regions[0]["x"] == 0 and regions[0]["y"] == 0 and regions[0]["w"] < 0.2
    json.dumps(regions)                                 # plain numbers, safe to send to the browser


def test_attention_gives_nothing_when_no_square_matters():
    assert L.attention_regions(panel(), lambda ims: [0.8] * len(ims), "x") == []


def test_locate_never_breaks_the_diagnosis(tmp_path):
    f = tmp_path / "p.png"
    cv2.imwrite(str(f), panel())

    def broken(images):
        raise RuntimeError("boom")
    assert L.locate(f, "dust", broken) == {"method": "none", "regions": []}
    assert L.locate(tmp_path / "missing.png", "dust") == {"method": "none", "regions": []}


def test_prediction_returns_regions(isolated_env, tmp_path):
    f = tmp_path / "p.png"
    cv2.imwrite(str(f), panel([(300, 150)]))
    r = vp.predict(f)                                   # no trained model: the quick check path
    assert "regions" in r and "region_method" in r
    assert r["region_method"] in ("spots", "attention", "none")


def test_draw_writes_a_marked_copy(tmp_path):
    f = tmp_path / "p.png"
    cv2.imwrite(str(f), panel([(300, 150)]))
    result = {"severity": "warning", "regions": L.find_spots(cv2.imread(str(f)))}
    out = L.draw(f, result, tmp_path / "marked.jpg")
    marked = cv2.imread(str(out))
    assert marked.shape == (675, 900, 3)                # small photos are enlarged so labels stay sharp
    plain = cv2.resize(cv2.imread(str(f)), (900, 675), interpolation=cv2.INTER_CUBIC)
    assert (np.abs(marked.astype(int) - plain.astype(int)) > 60).any()


def test_telegram_gets_the_marked_photo_and_it_is_cleaned_up(tmp_path, monkeypatch):
    f = tmp_path / "p.png"
    cv2.imwrite(str(f), panel([(300, 150)]))
    sent = {}

    def fake_send(path, caption):
        sent["path"], sent["caption"] = str(path), caption
        sent["existed"] = (tmp_path / "p_marked.jpg").exists()
        return True
    monkeypatch.setattr(notify.telegram, "send_photo", fake_send)
    result = {"fault_type": "bird_droppings", "confidence": 99.5, "severity": "warning",
              "recommendation": "Clean it.", "region_method": "spots",
              "regions": [{"x": 0.3, "y": 0.2, "w": 0.1, "h": 0.1, "label": "Bird dropping"}]}
    assert notify.notify_cv_fault(str(f), "Panel-A", result)
    assert sent["path"].endswith("p_marked.jpg") and sent["existed"]
    assert "1 spot boxed on the photo" in sent["caption"]
    assert not (tmp_path / "p_marked.jpg").exists()


def test_telegram_sends_plain_photo_when_nothing_is_marked(tmp_path, monkeypatch):
    f = tmp_path / "p.png"
    cv2.imwrite(str(f), panel())
    sent = {}
    monkeypatch.setattr(notify.telegram, "send_photo",
                        lambda p, c: sent.update(path=str(p), caption=c) or True)
    notify.notify_cv_fault(str(f), "Panel-A", {"fault_type": "dust", "confidence": 80.0,
                                               "severity": "warning", "recommendation": "Clean it.",
                                               "regions": [], "region_method": "none"})
    assert sent["path"] == str(f) and "Marked:" not in sent["caption"]


def test_scoring_the_test_set_skips_marking(isolated_env, tmp_path, monkeypatch):
    f = tmp_path / "p.png"
    cv2.imwrite(str(f), panel([(300, 150)]))
    monkeypatch.setattr(vp, "locate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    r = vp.predict(f, mark=False)
    assert r["regions"] == [] and r["region_method"] == "none"
