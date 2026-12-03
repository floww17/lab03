import hashlib
import json
from pathlib import Path
from src.groups import group_of

root = Path("data/ppe_grouped")
manifest = {}
for s in ("train", "valid", "test"):
    names = sorted(p.name for p in (root / s / "images").glob("*"))
    manifest[s] = [{"file": n, "group": group_of(n)} for n in names]

text = json.dumps(manifest, indent=1, ensure_ascii=False)
Path("data/splits_manifest.json").write_text(text, encoding="utf-8")
print({s: len(v) for s, v in manifest.items()})
print("sha256:", hashlib.sha256(text.encode("utf-8")).hexdigest())