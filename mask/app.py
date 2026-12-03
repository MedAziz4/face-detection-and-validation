"""FastAPI mask classifier. Uploaded images must already be face crops."""
from __future__ import annotations

import io
import math
import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODE = os.getenv("MASK_MODE", "mock").lower()
if MODE not in {"mock", "model"}:
    raise ValueError("MASK_MODE must be 'mock' or 'model'.")
MODEL_PATH = os.getenv("MASK_MODEL", "artifacts/mask/models/mask.keras")
state: dict[str, Any] = {"model": None}


def label_from_score(score_no_mask: float) -> tuple[str, float]:
    """Convert the sigmoid score for no_mask into a label and its confidence."""
    if not math.isfinite(score_no_mask) or not 0.0 <= score_no_mask <= 1.0:
        raise ValueError("The sigmoid score must be finite and in [0, 1].")
    label = "no_mask" if score_no_mask > 0.5 else "mask"
    confidence = score_no_mask if label == "no_mask" else 1.0 - score_no_mask
    return label, confidence


@asynccontextmanager
async def lifespan(_: FastAPI):
    if MODE == "model":
        import tensorflow as tf

        if not os.path.isfile(MODEL_PATH):
            raise RuntimeError(f"Mask model not found: {MODEL_PATH}")
        state["model"] = tf.keras.models.load_model(MODEL_PATH)
    yield


app = FastAPI(title="Face-mask classifier", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    if MODE == "model" and state["model"] is None:
        raise HTTPException(503, "model_not_loaded")
    return {"status": "ok", "mode": MODE, "input": "face_crop"}


def preprocess(image: Image.Image) -> np.ndarray:
    import tensorflow as tf

    rgb = image.convert("RGB").resize((224, 224))
    pixels = np.asarray(rgb, dtype=np.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(pixels)[None, ...]


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, str | float]:
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, "invalid_image") from exc

    if MODE == "mock":
        return {"label": "mask", "confidence": 0.5}

    model = state["model"]
    if model is None:
        raise HTTPException(503, "model_not_loaded")
    try:
        score_no_mask = float(np.asarray(model.predict(preprocess(image), verbose=0)).reshape(-1)[0])
        label, confidence = label_from_score(score_no_mask)
    except ValueError as exc:
        raise HTTPException(500, "invalid_model_output") from exc
    return {"label": label, "confidence": confidence}
