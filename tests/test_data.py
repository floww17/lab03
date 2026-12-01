import hashlib
from pathlib import Path
from src.groups import group_of

ROOT = Path("data/ppe_grouped")
PARTS = ("train", "valid", "test")

def imgs(s):
    return sorted((ROOT / s / "images").glob("*"))

def test_pairs_and_labels():
    for s in PARTS:
        for img in imgs(s):
            lbl = ROOT / s / "labels" / (img.stem + ".txt")
            assert lbl.exists(), img.name
            for line in lbl.read_text().splitlines():
                p = line.split()
                assert len(p) == 5
                assert 0 <= int(p[0]) < 10
                assert all(0 <= float(x) <= 1 for x in p[1:])

def test_no_group_overlap():
    g = {s: {group_of(p.name) for p in imgs(s)} for s in PARTS}
    assert not g["train"] & g["valid"]
    assert not g["train"] & g["test"]
    assert not g["valid"] & g["test"]

def test_no_hash_or_name_overlap():
    h = {s: {hashlib.md5(p.read_bytes()).hexdigest() for p in imgs(s)} for s in PARTS}
    n = {s: {p.name for p in imgs(s)} for s in PARTS}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        assert not h[a] & h[b]
        assert not n[a] & n[b]