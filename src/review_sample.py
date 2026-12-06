import csv
import random
from pathlib import Path

import cv2
import numpy as np

NAMES = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person',
         'Safety Cone', 'Safety Vest', 'machinery', 'vehicle']
ROOT = Path("data/ppe_grouped")
OUT = Path("reports/review")
SEED = 42


def read_boxes(p):
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            q = line.split()
            if len(q) == 5:
                out.append((int(q[0]), *map(float, q[1:])))
    return out


def small_or_overlap(boxes):
    for _, _, _, w, h in boxes:
        if w * h < 0.005:
            return True
    xyxy = [(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for _, cx, cy, w, h in boxes]
    for i in range(len(xyxy)):
        for j in range(i + 1, len(xyxy)):
            a, b = xyxy[i], xyxy[j]
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if small > 0 and ix * iy / small > 0.5:
                return True
    return False


def main():
    items = []
    for s in ("train", "valid"):
        for img in sorted((ROOT / s / "images").glob("*")):
            items.append((s, img, read_boxes(ROOT / s / "labels" / (img.stem + ".txt"))))

    rng = random.Random(SEED)
    rnd = rng.sample(items, 30)
    used = {x[1] for x in rnd}
    pool = [x for x in items if x[1] not in used and x[2] and small_or_overlap(x[2])]
    hard = rng.sample(pool, min(10, len(pool)))

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, group in (("random", rnd), ("small_or_overlap", hard)):
        for k, (s, img, boxes) in enumerate(group, 1):
            im = cv2.imdecode(np.fromfile(str(img), np.uint8), cv2.IMREAD_COLOR)
            h, w = im.shape[:2]
            sc = 960 / max(h, w)
            im = cv2.resize(im, (int(w * sc), int(h * sc)))
            H, W = im.shape[:2]
            for c, cx, cy, bw, bh in boxes:
                p1 = (int((cx - bw / 2) * W), int((cy - bh / 2) * H))
                p2 = (int((cx + bw / 2) * W), int((cy + bh / 2) * H))
                cv2.rectangle(im, p1, p2, (0, 200, 0), 2)
                cv2.putText(im, NAMES[c], (p1[0] + 2, p1[1] + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            name = f"{kind}_{k:02d}.jpg"
            cv2.imencode(".jpg", im)[1].tofile(str(OUT / name))
            rows.append([kind, name, s, img.name, len(boxes), "", "", "", "", "", "", ""])

    with open("reports/review_checklist.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["kind", "preview", "part", "file", "n_boxes", "missed", "extra",
                     "wrong_class", "loose_or_tight", "cut_or_occluded",
                     "duplicate_or_neighbor", "note"])
        wr.writerows(rows)
    print("случайных:", len(rnd), "малых/перекрытых:", len(hard), "кандидатов в пуле:", len(pool))


if __name__ == "__main__":
    main()