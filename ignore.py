#!/usr/bin/env python3
"""«Це не людина»: місця на кадрі, де детектор помиляється.

YOLO інколи бачить людину там, де стоїть крісло з накинутим одягом.
Власник у журналі HomeOS тисне «Not a person» на хибному записі — його
рамка потрапляє сюди (ignore_boxes.json, координати 0..1).

Далі детекція того ж класу ігнорується, якщо:
  * її рамка майже збігається з запам'ятованою (IoU >= IOU_MIN), і
  * впевненість YOLO нижча за MAX_CONF.
Справжня людина біля крісла дає іншу рамку або вищу впевненість —
її детектор не пропустить.
"""
import json
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
IGNORE_PATH = HERE / "ignore_boxes.json"
IOU_MIN = 0.6
MAX_CONF = 0.6
MAX_ITEMS = 30

_lock = threading.Lock()
_cache = {"mtime": None, "items": []}


def _clean_box(box):
    try:
        x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in box)
    except (TypeError, ValueError):
        return None
    if x2 - x1 < 0.01 or y2 - y1 < 0.01:
        return None
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def _normalize(raw):
    items = []
    for it in (raw.get("items") if isinstance(raw, dict) else None) or []:
        if not isinstance(it, dict):
            continue
        box = _clean_box(it.get("box"))
        cls = str(it.get("cls") or "")[:24]
        if not box or not cls:
            continue
        items.append({"id": str(it.get("id") or uuid.uuid4().hex[:8])[:16], "cls": cls,
                      "box": box, "added": float(it.get("added") or 0),
                      "note": str(it.get("note") or "")[:80]})
    return items[:MAX_ITEMS]


def load():
    """Список ігнорованих рамок (кешується за mtime файлу)."""
    with _lock:
        try:
            mtime = IGNORE_PATH.stat().st_mtime
        except OSError:
            _cache.update(mtime=None, items=[])
            return []
        if mtime != _cache["mtime"]:
            try:
                items = _normalize(json.loads(IGNORE_PATH.read_text()))
            except (OSError, ValueError):
                items = []
            _cache.update(mtime=mtime, items=items)
        return [dict(i) for i in _cache["items"]]


def _save(items):
    tmp = IGNORE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({"items": items}, indent=1))
    tmp.replace(IGNORE_PATH)


def add(cls, box, note=""):
    """Запам'ятати рамку (0..1). Повертає новий запис або None."""
    box = _clean_box(box)
    cls = str(cls or "")[:24]
    if not box or not cls:
        return None
    items = load()
    # та сама рамка вже є — не дублювати
    for it in items:
        if it["cls"] == cls and iou(it["box"], box) >= 0.85:
            return it
    it = {"id": uuid.uuid4().hex[:8], "cls": cls, "box": box,
          "added": round(time.time(), 1), "note": str(note or "")[:80]}
    items.append(it)
    _save(items[-MAX_ITEMS:])
    return it


def remove(item_id):
    items = load()
    left = [i for i in items if i["id"] != str(item_id)]
    if len(left) == len(items):
        return False
    _save(left)
    return True


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def is_ignored(cls, box_norm, conf, items=None):
    if conf >= MAX_CONF:
        return False
    for it in (load() if items is None else items):
        if it["cls"] == cls and iou(it["box"], box_norm) >= IOU_MIN:
            return True
    return False


def filter_raw(raw, shape, names):
    """raw — [(box_px, conf, cls_id)] → без ігнорованих. names: id → назва класу."""
    items = load()
    if not items:
        return raw
    h, w = shape[:2]
    out = []
    for bx, conf, c in raw:
        x1, y1, x2, y2 = map(float, bx)
        norm = [x1 / w, y1 / h, x2 / w, y2 / h]
        if is_ignored(names.get(c, ""), norm, float(conf), items):
            continue
        out.append((bx, conf, c))
    return out
