"""Refusing photos that aren't solar panels."""
import cv2
import numpy as np

from suriamind.vision import panel_check as pc
from suriamind.vision import predict as vp
from tests.test_locate import panel


def rubbish(seed=0, size=(600, 800)):
    """A colourful clutter of blobs in every direction: nothing like a panel."""
    rng = np.random.default_rng(seed)
    img = np.full((*size, 3), 200, np.uint8)
    for _ in range(400):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        centre = (int(rng.integers(0, size[1])), int(rng.integers(0, size[0])))
        axes = (int(rng.integers(5, 40)), int(rng.integers(5, 25)))
        cv2.ellipse(img, centre, axes, float(rng.integers(0, 180)), 0, 360, c, -1)
    return img


def save(tmp_path, img, name="p.png"):
    f = tmp_path / name
    cv2.imwrite(str(f), img)
    return f


def test_panels_look_like_panels():
    assert pc.looks_like_panel(pc.measure(panel([(300, 150)])))
    dark = (panel() * 0.55).astype(np.uint8)
    assert pc.looks_like_panel(pc.measure(dark))
    assert pc.looks_like_panel(pc.measure(cv2.rotate(panel(), cv2.ROTATE_90_CLOCKWISE)))


def test_clutter_and_blank_photos_do_not():
    assert not pc.looks_like_panel(pc.measure(rubbish()))
    assert not pc.looks_like_panel(pc.measure(np.full((300, 400, 3), (120, 60, 30), np.uint8)))


def test_rules(tmp_path):
    p, r = save(tmp_path, panel(), "panel.png"), save(tmp_path, rubbish(), "rubbish.png")
    assert pc.check(p, "dust", 80.0, "yolov8", 50)["is_panel"]
    assert not pc.check(p, "dust", 40.0, "yolov8", 50)["is_panel"]          # model unsure
    assert not pc.check(r, "bird_droppings", 57.0, "yolov8", 50)["is_panel"]  # like the rubbish-pile photo
    assert not pc.check(r, "bird_droppings", 100.0, "yolov8", 50)["is_panel"]  # sure isn't enough
    assert not pc.check(p, "not_panel", 99.0, "yolov8", 50)["is_panel"]       # a not_panel class is obeyed
    assert not pc.check(r, "dust", None, "heuristic", 50)["is_panel"]         # no model: the image decides
    assert pc.check(tmp_path / "missing.png", "dust", 80.0, "yolov8", 50)["is_panel"]   # can't measure


def test_prediction_marks_not_panel(isolated_env, tmp_path, monkeypatch):
    r = vp.predict(save(tmp_path, rubbish()))
    assert r["is_panel"] is False and r["fault_type"] == "not_panel" and r["regions"] == []
    assert "doesn't look like a solar panel" in r["recommendation"] and r["severity"] == "normal"
    monkeypatch.setenv("PANEL_CHECK", "false")
    assert vp.predict(save(tmp_path, rubbish(), "b.png"))["is_panel"] is True
    assert vp.predict(save(tmp_path, panel(), "c.png"))["is_panel"] is True
