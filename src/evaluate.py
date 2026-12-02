import sys
from pathlib import Path
from ultralytics import YOLO


def main():
    name, data, imgsz = sys.argv[1], sys.argv[2], int(sys.argv[3])
    runs = Path("runs/ppe").resolve()
    model = YOLO(str(runs / name / "weights" / "best.pt"))
    m = model.val(data=data, split="test", imgsz=imgsz, project=str(runs),
                  name=name + "-test", exist_ok=True, plots=True, workers=2)
    print("mAP50:", m.box.map50, "mAP50-95:", m.box.map)
    print("P:", m.box.p, "R:", m.box.r)
    print("AP50 по классам:", m.box.ap50)
    print("классы:", m.names)


if __name__ == "__main__":
    main()