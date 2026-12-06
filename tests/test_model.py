from pathlib import Path
import pytest

W = Path("runs/ppe/e1-opora/weights/best.pt")
IMGS = sorted(Path("data/ppe_grouped/valid/images").glob("*"))


@pytest.mark.skipif(not W.exists() or not IMGS, reason="нет весов или данных")
def test_predict_schema():
    from ultralytics import YOLO
    r = YOLO(str(W)).predict(str(IMGS[0]), imgsz=640, verbose=False)[0]
    assert r.boxes.xyxy.shape[1] == 4
    for c, cf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        assert 0 <= int(c) < 10 and 0 <= cf <= 1