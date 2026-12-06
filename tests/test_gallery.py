import numpy as np
from src.error_gallery import build_gallery, draw_tile, iou, TILE, COLS


def test_iou_basic():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert 0 < iou((0, 0, 10, 10), (5, 0, 15, 10)) < 1


def test_gallery_size():
    img = np.zeros((480, 640, 3), np.uint8)
    t = draw_tile(img, [(0, (10, 10, 100, 100))], [(0, 0.9, (20, 20, 110, 110))],
                  (20, 20, 110, 110), "x")
    assert t.shape == (TILE, TILE, 3)
    assert build_gallery([t] * 5).shape == (2 * TILE, COLS * TILE, 3)