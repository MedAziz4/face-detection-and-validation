# -*- coding: utf-8 -*-
"""FastAPI endpoints for face detection."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

import crops
from detector.backends import (
    CKPT,
    CONF,
    DETECTOR,
    MP_MODEL,
    MP_URL,
    NMS_IOU,
    PROJECT_ROOT,
    MediaPipeBackend,
    ScratchBackend,
    make_backend,
)

backend = None


@asynccontextmanager
async def lifespan(app):
    global backend
    backend = make_backend(DETECTOR)
    print(f"[detector] loaded backend = {backend.label}")
    yield


app = FastAPI(title="Face detector service (Person 1)", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "detector": backend.label if backend else None,
        "stand_in": DETECTOR != "scratch",
    }


@app.post("/detect")
async def detect_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    try:
        rgb = crops.bytes_to_rgb(data)
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image")
    height, width = rgb.shape[:2]
    faces = backend.detect(rgb)
    return {
        "image_size": [int(width), int(height)],
        "faces": faces,
        "detector": backend.label,
    }
