import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

NAMES = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person',
         'Safety Cone', 'Safety Vest', 'machinery', 'vehicle']
CRITICAL = {2, 3, 4}
CONF, IOU_MATCH = 0.25, 0.5
TILE, COLS, MAX_TILES = 320, 4, 12
CATS = ["1_fp_high_conf", "2_missed_critical", "3_low_iou",
        "4_class_confusion", "5_small_or_cut", "6_suspect_gt"]


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def read_gt(path, w, h):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c = int(p[0])
            cx, cy, bw, bh = map(float, p[1:])
            out.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                            (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(preds, gts):
    """Жадное сопоставление по убыванию уверенности, класс и IoU >= 0.5."""
    used, tp = set(), {}
    for i in sorted(range(len(preds)), key=lambda k: -preds[k][1]):
        c, _, b = preds[i]
        best, bj = IOU_MATCH, None
        for j, (gc, gb) in enumerate(gts):
            if j in used or gc != c:
                continue
            v = iou(b, gb)
            if v >= best:
                best, bj = v, j
        if bj is not None:
            used.add(bj)
            tp[i] = best
    return tp, used


def find_events(preds, gts, w, h):
    tp, used = match(preds, gts)
    ev = []
    for i, (c, conf, b) in enumerate(preds):
        same = max([iou(b, g) for gc, g in gts if gc == c] or [0.0])
        other = max([iou(b, g) for gc, g in gts if gc != c] or [0.0])
        if i not in tp:
            if conf >= 0.5:
                ev.append(("1_fp_high_conf", c, conf, same, b))
            if other >= IOU_MATCH:
                ev.append(("4_class_confusion", c, conf, other, b))
            if conf >= 0.7 and max(same, other) < 0.1:
                ev.append(("6_suspect_gt", c, conf, 0.0, b))
        if 0.3 <= same < 0.6:
            ev.append(("3_low_iou", c, conf, same, b))
    for j, (gc, gb) in enumerate(gts):
        if j in used:
            continue
        if gc in CRITICAL:
            ev.append(("2_missed_critical", gc, 0.0, 0.0, gb))
        area = (gb[2] - gb[0]) * (gb[3] - gb[1]) / (w * h)
        cut = gb[0] <= 1 or gb[1] <= 1 or gb[2] >= w - 1 or gb[3] >= h - 1
        if area < 0.005 or cut:
            ev.append(("5_small_or_cut", gc, 0.0, 0.0, gb))
    return ev


def draw_tile(img, gts, preds, ev_box, caption, size=TILE):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = int(w * s), int(h * s)
    canvas = np.full((size, size, 3), 114, np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = cv2.resize(img, (nw, nh))

    def r(b):
        return (int(b[0] * s + ox), int(b[1] * s + oy)), (int(b[2] * s + ox), int(b[3] * s + oy))

    for _, g in gts:
        cv2.rectangle(canvas, *r(g), (0, 200, 0), 1)
    for _, _, b in preds:
        cv2.rectangle(canvas, *r(b), (0, 0, 230), 1)
    cv2.rectangle(canvas, *r(ev_box), (0, 255, 255), 3)
    cv2.rectangle(canvas, (0, 0), (size, 16), (0, 0, 0), -1)
    cv2.putText(canvas, caption[:48], (3, 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (255, 255, 255), 1)
    return canvas


def build_gallery(tiles, cols=COLS, size=TILE):
    rows = max(1, -(-len(tiles) // cols))
    out = np.full((rows * size, cols * size, 3), 255, np.uint8)
    for k, t in enumerate(tiles):
        r_, c_ = divmod(k, cols)
        out[r_ * size:(r_ + 1) * size, c_ * size:(c_ + 1) * size] = t
    return out


def main():
    from ultralytics import YOLO
    name, imgsz = sys.argv[1], int(sys.argv[2])
    split = sys.argv[3] if len(sys.argv) > 3 else "test"
    root = Path("data/ppe_grouped") / split
    out = Path("reports/gallery") / name
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(Path("runs/ppe").resolve() / name / "weights" / "best.pt"))

    store, rows = defaultdict(list), []
    for p in sorted((root / "images").glob("*")):
        img = imread(p)
        h, w = img.shape[:2]
        r = model.predict(img, imgsz=imgsz, conf=CONF, verbose=False)[0]
        preds = [(int(c), float(cf), tuple(b)) for c, cf, b in
                 zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
        gts = read_gt(root / "labels" / (p.stem + ".txt"), w, h)
        for cat, c, conf, v, b in find_events(preds, gts, w, h):
            rows.append([cat, p.name, NAMES[c], round(conf, 3), round(v, 3)]
                        + [round(x, 1) for x in b])
            cap = f"{NAMES[c]} conf={conf:.2f} iou={v:.2f}"
            store[cat].append((conf, p, preds, gts, b, cap))

    with open(out / "events.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["category", "file", "class", "conf", "iou", "x1", "y1", "x2", "y2"])
        wr.writerows(rows)

    for cat in CATS:
        items = store[cat][:]
        random.Random(42).shuffle(items)
        items.sort(key=lambda t: -t[0])
        seen, tiles = set(), []
        for conf, p, preds, gts, b, cap in items:
            if p.name in seen or len(tiles) >= MAX_TILES:
                continue
            seen.add(p.name)
            tiles.append(draw_tile(imread(p), gts, preds, b, cap))
        cv2.imencode(".jpg", build_gallery(tiles))[1].tofile(str(out / f"{cat}.jpg"))
        print(f"{cat}: событий {len(items)}, изображений {len({t[1].name for t in items})}, "
              f"в галерее {len(tiles)}")


if __name__ == "__main__":
    main()