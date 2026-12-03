# -*- coding: utf-8 -*-
"""
detector_service.py  —  الشخص 1
================================================================
خدمة الكاشف (FastAPI):
    POST /detect   (ملف صورة)  ->  {"image_size": [w, h], "faces": [{"box": [x, y, w, h], "score": 0.93}],
                                    "detector": "scratch" | "mediapipe (stand-in)"}
    GET  /health               ->  {"status": "ok", "detector": ..., "stand_in": true/false}

المفتاح DETECTOR يختار المحرّك:
    DETECTOR=scratch    -> كاشفنا المبني من الصفر (checkpoint في DETECTOR_CKPT)
    DETECTOR=mediapipe  -> بديل مؤقت (stand-in) فقط للدمج — يجب ذِكره دائمًا في العرض والشرائح!
ملاحظة: الحقل "detector" إضافي على العقد ولا يكسر الـ gateway (يتجاهله)، لكنه يضمن أن البديل موسوم.

التشغيل:
    python -m uvicorn detector.detector_service:app --port 8001

DETECTOR=scratch uses artifacts/detector/checkpoints/best.pt by default.
المتطلبات: fastapi uvicorn python-multipart torch opencv-python numpy  (+ mediapipe للبديل)
"""
import os
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException

import crops

DETECTOR = os.environ.get("DETECTOR", "scratch").strip().lower()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CKPT = os.environ.get(
    "DETECTOR_CKPT",
    str(PROJECT_ROOT / "artifacts" / "detector" / "checkpoints" / "best.pt"),
)
CONF = os.environ.get("DETECTOR_CONF")          # إن لم يُحدَّد نأخذ العتبة المحفوظة في الـ checkpoint
NMS_IOU = float(os.environ.get("DETECTOR_NMS_IOU", 0.5))
MP_MODEL = os.environ.get(
    "MEDIAPIPE_MODEL",
    str(PROJECT_ROOT / "artifacts" / "detector" / "blaze_face_short_range.tflite"),
)
MP_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
          "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")


class ScratchBackend:
    """كاشفنا من الصفر."""
    label = "scratch"

    def __init__(self, ckpt_path):
        import torch
        from detector import detector_lib as D
        self.D = D
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, cfg = D.load_detector(ckpt_path, self.device)
        self.conf = float(CONF) if CONF else float(cfg.get("conf_thresh", 0.5))
        self.img_size = int(cfg.get("img_size", D.IMG_SIZE))

    def detect(self, rgb):
        return self.D.detect(self.model, rgb, self.conf, NMS_IOU, self.device, self.img_size)


class MediaPipeBackend:
    """بديل مؤقت (stand-in): MediaPipe Tasks FaceDetector. ليس جزءًا من نتائجنا أبدًا."""
    label = "mediapipe (stand-in)"

    def __init__(self, model_path=MP_MODEL, min_conf=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not os.path.exists(model_path):
            urllib.request.urlretrieve(MP_URL, model_path)
        self.mp = mp
        opts = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            min_detection_confidence=float(min_conf if min_conf is not None else (CONF or 0.5)))
        self.det = vision.FaceDetector.create_from_options(opts)

    def detect(self, rgb):
        H, W = rgb.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        faces = []
        for d in self.det.detect(img).detections:
            b = d.bounding_box
            x0, y0 = max(float(b.origin_x), 0.0), max(float(b.origin_y), 0.0)
            x1, y1 = min(float(b.origin_x + b.width), W), min(float(b.origin_y + b.height), H)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            faces.append({"box": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
                          "score": round(float(d.categories[0].score), 4)})
        return faces


def make_backend(name=DETECTOR):
    if name == "scratch":
        return ScratchBackend(CKPT)
    if name == "mediapipe":
        return MediaPipeBackend()
    raise ValueError("DETECTOR must be 'scratch' or 'mediapipe'")


backend = None


@asynccontextmanager
async def lifespan(app):
    global backend
    backend = make_backend(DETECTOR)          # تحميل النموذج مرة واحدة عند الإقلاع
    print(f"[detector] loaded backend = {backend.label}")
    yield


app = FastAPI(title="Face detector service (Person 1)", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "detector": backend.label if backend else None,
            "stand_in": DETECTOR != "scratch"}


@app.post("/detect")
async def detect_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    try:
        rgb = crops.bytes_to_rgb(data)        # التحويل BGR->RGB في مكان واحد (crops.py)
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image")
    h, w = rgb.shape[:2]
    faces = backend.detect(rgb)
    return {"image_size": [int(w), int(h)], "faces": faces, "detector": backend.label}
