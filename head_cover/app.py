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
MODEL_PATH = os.getenv(
    "HEAD_COVER_MODEL", "artifacts/head_cover/models/head_cover_B.keras"
)
state: dict[str, Any] = {"model": None, "mode": MODE}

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
    yield

app = FastAPI(title="Head-cover classifier", version="1.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    if MODE == "model" and state["model"] is None:
        raise HTTPException(503, "model_not_loaded")
    return {"status": "ok", "mode": MODE, "variant": "B"}

def preprocess(image: Image.Image) -> np.ndarray:
    import tensorflow as tf
    rgb = image.convert("RGB").resize((224, 224))
    return tf.keras.applications.mobilenet_v2.preprocess_input(np.asarray(rgb, dtype=np.float32))[None, ...]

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
    score_no_cap = float(np.asarray(model.predict(preprocess(image), verbose=0)).reshape(-1)[0])
    label, confidence = label_from_score(score_no_cap)
    return {"label": label, "confidence": confidence}
