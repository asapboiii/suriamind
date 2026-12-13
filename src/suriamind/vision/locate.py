"""Where on the photo is the fault? Boxes to draw on the panel scan result.

YOLOv8 here is a *classifier*: it answers "this photo shows bird droppings" but not
where they are. Two ways are used to mark the place, and the result says which:

  spots      Bird droppings are small bright marks on dark solar cells. Image
             processing (OpenCV) finds each one: bright spots that stand out from the
             cells around them, after removing the long bright lines of the frames and
             cell grid. Each box is one dropping (or a tight cluster of splashes).
  attention  For other faults (dust, damage, shading), the model's own focus is
             measured by occlusion (Zeiler & Fergus, 2014): grey out one part of the
             photo at a time and see how much the model's confidence drops. The boxes
             mark the parts it relied on most. This shows *where the model looked*,
             not an outline of the fault.

Exact boxes for every fault type would need a detection model trained on photos
with boxes drawn by hand (future work).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

WORK_SIZE = 800          # longer side used for the spot search (photos are resized to this)
MAX_SPOTS = 12
OCCLUSION_GRID = 6       # 6 × 6 squares greyed out, one at a time
ATTENTION_KEEP = 0.6     # squares whose effect is at least 60% of the strongest are marked
SPOT_LABEL = "Bird dropping"


def _line_kernels(length: int) -> list[np.ndarray]:
    """Straight-line kernels at several angles: the frames and cell grid are lines."""
    import cv2

    kernels = []
    for angle in (0, 5, -5, 10, -10, 20, -20, 90, 85, 95, 80, 100, 70, 110):
        k = np.zeros((length, length), np.uint8)
        c = length // 2
        dx, dy = np.cos(np.radians(angle)) * c, np.sin(np.radians(angle)) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
        kernels.append(k)
    return kernels


def find_spots(image: np.ndarray) -> list[dict]:
    """Bright marks on the dark cells (bird droppings). `image` is BGR.

    Returns boxes as fractions of the image size: x, y, w, h in 0–1.
    """
    import cv2

    h0, w0 = image.shape[:2]
    scale = min(1.0, WORK_SIZE / max(h0, w0))            # shrink big photos; never blow small ones up
    img = cv2.resize(image, (max(1, round(w0 * scale)), max(1, round(h0 * scale))),
                     interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    h, w = img.shape[:2]
    light = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]

    # 1. take out long straight bright lines (frames, cell grid, busbars) before anything else:
    #    a grey-level opening with a line keeps only what is bright along that whole line
    length = max(15, max(h, w) // 7)
    thick = cv2.dilate(light, np.ones((3, 3), np.uint8))   # 1-pixel lines that wobble still fit the kernel
    lines = np.zeros_like(light)
    for kern in _line_kernels(length):
        lines = np.maximum(lines, cv2.morphologyEx(thick, cv2.MORPH_OPEN, kern))
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    rest = cv2.subtract(light, lines)                    # brightness that is not part of a line

    # 2. bright compared with its surroundings, and not strongly coloured
    k = max(9, (max(h, w) // 25) | 1)
    tophat = cv2.morphologyEx(rest, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    level = max(30.0, float(np.percentile(tophat, 99.5)) * 0.45)
    spots = ((tophat >= level) & (sat < 110)).astype(np.uint8)
    spots = cv2.morphologyEx(spots, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # 3. join the splashes of one dropping, then keep marks that sit on dark cells
    j = max(5, (max(h, w) // 90) | 1)
    joined = cv2.dilate(spots, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (j, j)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    dark_cells = (light < np.percentile(light, 60)).astype(np.uint8)
    min_area = max(6, int(h * w * 0.00006))
    found = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        comp = labels == i
        area = int((comp & (spots > 0)).sum())
        if area < min_area:
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > 6 and area / (bw * bh) < 0.3:
            continue                                   # a thin leftover line, not a dropping
        ring = cv2.dilate(comp.astype(np.uint8), np.ones((7, 7), np.uint8)) & (1 - comp.astype(np.uint8))
        if ring.sum() == 0 or dark_cells[ring > 0].mean() < 0.45:
            continue                                   # not on the cells (sky, frame edge, glare)
        pad = max(2, round(max(h, w) / 200))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        found.append({"x": x0 / w, "y": y0 / h, "w": (x1 - x0) / w, "h": (y1 - y0) / h, "area": area})
    found = _merge_touching(found, margin=0.01)
    found.sort(key=lambda r: r["area"], reverse=True)
    return [{k: round(float(v), 4) for k, v in r.items() if k != "area"} | {"label": SPOT_LABEL}
            for r in found[:MAX_SPOTS]]


def _merge_touching(boxes: list[dict], margin: float) -> list[dict]:
    """One box per dropping: join boxes that overlap or almost touch."""
    boxes = [dict(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if (a["x"] - margin < b["x"] + b["w"] and b["x"] - margin < a["x"] + a["w"]
                        and a["y"] - margin < b["y"] + b["h"] and b["y"] - margin < a["y"] + a["h"]):
                    x0, y0 = min(a["x"], b["x"]), min(a["y"], b["y"])
                    x1, y1 = max(a["x"] + a["w"], b["x"] + b["w"]), max(a["y"] + a["h"], b["y"] + b["h"])
                    boxes[i] = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "area": a["area"] + b["area"]}
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def attention_regions(image: np.ndarray, score, label: str) -> list[dict]:
    """Occlusion: grey out each square and measure the drop in the model's score.

    `score(list_of_bgr_images) -> list[float]` is the model's probability for the
    predicted class. Returns up to 3 boxes (fractions of the image size).
    """
    h, w = image.shape[:2]
    g = OCCLUSION_GRID
    xs, ys = np.linspace(0, w, g + 1).astype(int), np.linspace(0, h, g + 1).astype(int)
    grey = np.full_like(image, int(image.mean()))
    batch = []
    for r in range(g):
        for c in range(g):
            img = image.copy()
            img[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] = grey[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            batch.append(img)
    base = float(score([image])[0])
    drops = np.clip(base - np.array(score(batch), dtype=float), 0, None).reshape(g, g)
    if drops.max() <= 0.02:                            # nothing changes the answer much: no box
        return []
    import cv2

    keep = (drops >= drops.max() * ATTENTION_KEEP).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(keep, 4)
    regions = []
    for i in range(1, n):
        c, r, cw, rh, _ = stats[i]
        strength = float(drops[labels == i].max())
        regions.append({"x": xs[c] / w, "y": ys[r] / h, "w": (xs[c + cw] - xs[c]) / w,
                        "h": (ys[r + rh] - ys[r]) / h, "strength": strength})
    regions.sort(key=lambda r: r["strength"], reverse=True)
    return [{k: round(float(v), 4) for k, v in r.items() if k != "strength"} | {"label": label}
            for r in regions[:3]]


def locate(image_path: str | Path, fault: str, score=None) -> dict:
    """Boxes for the result. `score` is the model's scorer when YOLOv8 is used, else None."""
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or fault in ("clean", "unknown"):
        return {"method": "none", "regions": []}
    try:
        if fault == "bird_droppings":
            spots = find_spots(image)
            if spots:
                return {"method": "spots", "regions": spots}
        if score is not None:
            name = fault.replace("_", " ").capitalize()
            regions = attention_regions(image, score, f"{name} (model focus)")
            if regions:
                return {"method": "attention", "regions": regions}
    except Exception as exc:                            # a highlight must never break the diagnosis
        log.warning("Could not mark the fault on the photo: %s", exc)
    return {"method": "none", "regions": []}


def draw(image_path: str | Path, result: dict, out_path: str | Path) -> Path:
    """Save a copy of the photo with a numbered, labelled box on each region (for Telegram).

    Same rules as the web page: small photos are enlarged so labels stay sharp, and each
    label goes above its box, else below, else inside, keeping clear of other labels and boxes.
    """
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image {image_path}")
    h, w = image.shape[:2]
    scale = min(1600, max(900, w)) / w
    if scale != 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)),
                           interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        h, w = image.shape[:2]
    colour = {"normal": (77, 122, 31), "warning": (58, 162, 226), "critical": (24, 35, 180)}.get(
        result.get("severity"), (58, 162, 226))
    ink = (27, 38, 19) if result.get("severity") == "warning" else (255, 255, 255)
    lw, font, fs = max(2, round(w / 300)), cv2.FONT_HERSHEY_SIMPLEX, w / 1500
    thick = max(1, round(w / 700))
    rects = []
    for r in result.get("regions", []):
        x0, y0 = int(max(0.0, r["x"]) * w), int(max(0.0, r["y"]) * h)
        x1, y1 = min(w - 1, int((r["x"] + r["w"]) * w)), min(h - 1, int((r["y"] + r["h"]) * h))
        rects.append((x0, y0, x1, y1))
    for x0, y0, x1, y1 in rects:
        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 0), lw + 2)       # dark edge so it shows on white
        cv2.rectangle(image, (x0, y0), (x1, y1), colour, lw)
    placed: list[tuple[int, int, int, int]] = []

    def clash(box, others):
        return any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in others)

    for i, ((x0, y0, x1, y1), r) in enumerate(zip(rects, result.get("regions", []), strict=False), 1):
        tag = f"{i} {r.get('label', '')}".strip()
        (tw, th), base = cv2.getTextSize(tag, font, fs, thick)
        bw, bh = tw + 12, th + base + 10
        lx = max(0, min(x0, w - bw))
        others = [o for j, o in enumerate(rects, 1) if j != i]
        tries = [min(max(0, y), h - bh) for y in (y0 - bh, y1 + 1, y0)]
        ly = next((y for y in tries if not clash((lx, y, lx + bw, y + bh), placed + others)), None)
        if ly is None:
            ly = next((y for y in tries if not clash((lx, y, lx + bw, y + bh), placed)), tries[0])
        placed.append((lx, ly, lx + bw, ly + bh))
        cv2.rectangle(image, (lx, ly), (lx + bw, ly + bh), colour, -1)
        cv2.putText(image, tag, (lx + 6, ly + 5 + th), font, fs, ink, thick, cv2.LINE_AA)
    out_path = Path(out_path)
    cv2.imwrite(str(out_path), image)
    return out_path
