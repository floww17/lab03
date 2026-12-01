import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

CONFIGS = [("e1-opora", 640), ("e2-imgsz800", 800)]
N, WARMUP = 200, 20


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def stats(a):
    a = np.asarray(a)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95))}


def main():
    runs = Path("runs/ppe").resolve()
    imgs = sorted(Path("data/ppe_grouped/valid/images").glob("*"))
    dev = 0 if torch.cuda.is_available() else "cpu"
    result = {"device": torch.cuda.get_device_name(0) if dev == 0 else "cpu",
              "n": N, "warmup": WARMUP, "unit": "ms"}

    for name, imgsz in CONFIGS:
        model = YOLO(str(runs / name / "weights" / "best.pt"))
        kw = dict(imgsz=imgsz, device=dev, verbose=False)

        for i in range(WARMUP):
            model.predict(cv2.imread(str(imgs[i % len(imgs)])), **kw)
        sync()
        if dev == 0:
            torch.cuda.reset_peak_memory_stats()

        decode, call, total, pre, inf, post = [], [], [], [], [], []
        for i in range(N):
            p = str(imgs[i % len(imgs)])
            t0 = time.perf_counter()
            im = cv2.imread(p)
            t1 = time.perf_counter()
            r = model.predict(im, **kw)[0]
            sync()
            t2 = time.perf_counter()
            decode.append((t1 - t0) * 1000)
            call.append((t2 - t1) * 1000)
            total.append((t2 - t0) * 1000)
            pre.append(r.speed["preprocess"])
            inf.append(r.speed["inference"])
            post.append(r.speed["postprocess"])

        result[name] = {
            "imgsz": imgsz,
            "decode": stats(decode),
            "preprocess(resize+tensor)": stats(pre),
            "inference": stats(inf),
            "postprocess(NMS)": stats(post),
            "predict_call": stats(call),
            "total(decode+predict)": stats(total),
            "gpu_peak_mem_MB": (torch.cuda.max_memory_allocated() / 2**20) if dev == 0 else None,
        }
        print(name, imgsz, json.dumps(result[name], indent=1))

    Path("reports").mkdir(exist_ok=True)
    Path("reports/latency.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()