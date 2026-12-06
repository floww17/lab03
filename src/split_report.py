from collections import Counter, defaultdict
from pathlib import Path
from src.groups import group_of

root = Path("data/ppe_grouped")
where = defaultdict(Counter)
for s in ("train", "valid", "test"):
    for p in (root / s / "images").glob("*"):
        where[group_of(p.name)][s] += 1

top = sorted(where.items(), key=lambda kv: -sum(kv[1].values()))[:8]
for g, c in top:
    print(g[:40], dict(c))

for s in ("train", "valid", "test"):
    labels = list((root / s / "labels").glob("*.txt"))
    empty = sum(1 for p in labels if not p.read_text().strip())
    print(s, "изображений", len(labels), "пустых разметок", empty)