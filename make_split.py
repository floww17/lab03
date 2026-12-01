import re, shutil, random, hashlib
from pathlib import Path
from collections import defaultdict, Counter
from src.groups import group_of

SEED = 42
SRC = Path("data/data/raw_v30")
DST = Path("data/ppe_grouped")
TARGET = {"train": 0.70, "valid": 0.15, "test": 0.15}

NAMES25 = ['Excavator','Gloves','Hardhat','Ladder','Mask','NO-Hardhat','NO-Mask',
 'NO-Safety Vest','Person','SUV','Safety Cone','Safety Vest','bus','dump truck',
 'fire hydrant','machinery','mini-van','sedan','semi','trailer','truck and trailer',
 'truck','van','vehicle','wheel loader']
NAMES10 = ['Hardhat','Mask','NO-Hardhat','NO-Mask','NO-Safety Vest','Person',
 'Safety Cone','Safety Vest','machinery','vehicle']
MACH = {'Excavator','wheel loader','dump truck','machinery'}
VEH = {'SUV','bus','mini-van','sedan','semi','trailer','truck and trailer','truck','van','vehicle'}
DROP = {'Gloves','Ladder','fire hydrant'}

def remap(name):
    if name in DROP: return None
    if name in MACH: return NAMES10.index('machinery')
    if name in VEH: return NAMES10.index('vehicle')
    return NAMES10.index(name)

items = []
for s in ("train", "valid", "test"):
    for img in sorted((SRC / s / "images").glob("*")):
        lbl = SRC / s / "labels" / (img.stem + ".txt")
        items.append((img, lbl, group_of(img.name)))

groups = defaultdict(list)
for it in items:
    groups[it[2]].append(it)

random.seed(SEED)
keys = list(groups)
random.shuffle(keys)
keys.sort(key=lambda k: -len(groups[k]))

multi = [k for k in keys if len(groups[k]) > 1]
singles = [k for k in keys if len(groups[k]) == 1]
count = Counter()
assign = {}
for pool in (multi, singles):
    n = sum(len(groups[k]) for k in pool)
    pc = Counter()
    for k in pool:
        s = max(TARGET, key=lambda x: TARGET[x] * n - pc[x])
        assign[k] = s
        pc[s] += len(groups[k])
        count[s] += len(groups[k])

for s in TARGET:
    (DST / s / "images").mkdir(parents=True, exist_ok=True)
    (DST / s / "labels").mkdir(parents=True, exist_ok=True)

cls_count = {s: Counter() for s in TARGET}
hashes = {s: set() for s in TARGET}
for k, s in assign.items():
    for img, lbl, _ in groups[k]:
        shutil.copy2(img, DST / s / "images" / img.name)
        hashes[s].add(hashlib.md5(img.read_bytes()).hexdigest())
        lines = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) < 5: continue
                new = remap(NAMES25[int(p[0])])
                if new is None: continue
                lines.append(" ".join([str(new)] + p[1:]))
                cls_count[s][NAMES10[new]] += 1
        (DST / s / "labels" / (img.stem + ".txt")).write_text("\n".join(lines))

print("изображений:", dict(count))
print("групп:", Counter(assign.values()))
for s in TARGET:
    print(s, dict(cls_count[s]))
for a, b in (("train","valid"),("train","test"),("valid","test")):
    print("общие хэши", a, b, len(hashes[a] & hashes[b]))

import json
manifest = {s: sorted(p.name for p in (DST / s / "images").glob("*")) for s in TARGET}
Path("data").joinpath("splits_manifest.json").write_text(json.dumps(manifest, indent=1))