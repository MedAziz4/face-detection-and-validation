"""FastAPI coiffe. Ne recadre jamais les images reçues."""
from __future__ import annotations
import io, os
from contextlib import asynccontextmanager
from typing import Any
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

MODE = os.getenv("HEAD_COVER_MODE", "mock").lower()
if MODE not in {"mock", "model"}:
    raise ValueError("HEAD_COVER_MODE doit valoir 'mock' ou 'model'.")
MODEL_PATH = os.getenv("HEAD_COVER_MODEL", "artifacts/head_cover_B.keras")
state: dict[str, Any] = {
    "model": None,
    "mode": MODE,
    "image_size": (224, 224),
    "preprocess_in_model": False,
}

def image_size_from_model(model: Any) -> tuple[int, int]:
    """Return the model's required (width, height), with a safe dynamic fallback."""
    shape = model.input_shape
    if isinstance(shape, list):
        if len(shape) != 1:
            raise ValueError("Le classificateur doit accepter une seule image en entrée.")
        shape = shape[0]
    height, width = shape[1:3]
    return (int(width) if width is not None else 224, int(height) if height is not None else 224)

def label_from_score(score_no_cap: float) -> tuple[str, float]:
    """Le sigmoid est le score de no_cap; renvoie le label et son score."""
    if not 0.0 <= score_no_cap <= 1.0:
        raise ValueError("Le score sigmoid doit être dans [0, 1].")
    label = "no_cap" if score_no_cap > 0.5 else "cap"
    return label, score_no_cap if label == "no_cap" else 1.0 - score_no_cap

@asynccontextmanager
async def lifespan(_: FastAPI):
    if MODE == "model":
        import tensorflow as tf
        if not os.path.isfile(MODEL_PATH):
            raise RuntimeError(f"Modèle absent: {MODEL_PATH}")
        state["model"] = tf.keras.models.load_model(MODEL_PATH)
        state["image_size"] = image_size_from_model(state["model"])
        state["preprocess_in_model"] = any(
            layer.name.startswith("augmentation_")
            for layer in state["model"].layers
        )
    yield

app = FastAPI(title="Head-cover classifier", version="1.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    if MODE == "model" and state["model"] is None:
        raise HTTPException(503, "model_not_loaded")
    return {
        "status": "ok",
        "mode": MODE,
        "variant": "B",
        "image_size": list(state["image_size"]),
        "preprocessing": "inside_model" if state["preprocess_in_model"] else "api",
    }

def preprocess(
    image: Image.Image,
    size: tuple[int, int] = (224, 224),
    preprocessing_in_model: bool = False,
) -> np.ndarray:
    rgb = image.convert("RGB").resize(size)
    pixels = np.asarray(rgb, dtype=np.float32)
    if not preprocessing_in_model:
        import tensorflow as tf
        pixels = np.asarray(
            tf.keras.applications.mobilenet_v2.preprocess_input(pixels),
            dtype=np.float32,
        )
    return pixels[None, ...]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, "invalid_image") from exc
    if MODE == "mock":
        return {"label": "cap", "confidence": 0.5}
    model = state["model"]
    if model is None:
        raise HTTPException(503, "model_not_loaded")
    model_input = preprocess(
        image,
        state["image_size"],
        state["preprocess_in_model"],
    )
    score_no_cap = float(np.asarray(model.predict(model_input, verbose=0)).reshape(-1)[0])
    label, confidence = label_from_score(score_no_cap)
    return {"label": label, "confidence": confidence}
