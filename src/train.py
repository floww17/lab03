import sys
from pathlib import Path
import yaml
from ultralytics import YOLO


def main():
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    for a in sys.argv[2:]:
        k, v = a.split("=", 1)
        cfg[k] = yaml.safe_load(v)

    name = cfg.pop("name")
    model = YOLO(cfg.pop("model"))
    model.train(project=str(Path("runs/ppe").resolve()), name=name, exist_ok=True, **cfg)


if __name__ == "__main__":
    main()