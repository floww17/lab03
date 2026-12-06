import random
from pathlib import Path
import torch
from ultralytics import YOLO

random.seed(42)
dev = 0 if torch.cuda.is_available() else "cpu"
imgs = sorted(Path("data/ppe_grouped/valid/images").glob("*"))
sample = random.sample(imgs, 10)

Path("reports").mkdir(exist_ok=True)
Path("reports/e0_files.txt").write_text("\n".join(p.name for p in sample))

model = YOLO("yolov8n.pt")
results = model.predict([str(p) for p in sample], conf=0.25, device=dev,
                        save=True, project="runs/ppe", name="e0", exist_ok=True)
for p, r in zip(sample, results):
    found = [model.names[int(c)] for c in r.boxes.cls]
    print(p.name[:40], found)