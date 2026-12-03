"""Mocks locaux des quatre contrats HTTP du projet."""
from __future__ import annotations
from fastapi import FastAPI, File, UploadFile
import requests

detect_app = FastAPI(title="MOCK detector")
mask_app = FastAPI(title="MOCK mask")
head_app = FastAPI(title="MOCK head-cover")
gateway_app = FastAPI(title="MOCK gateway")

CASES = {
    "01_compliant": ("staff_03", "mask", "cap", "compliant", []),
    "02_no_mask": ("staff_03", "no_mask", "cap", "non_compliant", ["no_mask"]),
    "03_no_cap": ("staff_03", "mask", "no_cap", "non_compliant", ["no_cap"]),
    "04_unknown": ("unknown", "mask", "cap", "alert", ["unknown_identity"]),
}

@detect_app.get("/health")
def detect_health(): return {"status": "ok", "mode": "mock"}

@detect_app.post("/detect")
async def detect(file: UploadFile = File(...)):
    name = file.filename or ""
    if "05_no_face" in name: return {"image_size": [640, 360], "faces": []}
    return {"image_size": [640, 360], "faces": [{"box": [245, 60, 150, 190], "score": 0.99}]}

@mask_app.get("/health")
def mask_health(): return {"status": "ok", "mode": "mock"}

@mask_app.post("/predict")
async def mask_predict(file: UploadFile = File(...)):
    name = file.filename or ""
    label = "no_mask" if "02_no_mask" in name else "mask"
    return {"label": label, "confidence": 0.99}

@head_app.get("/health")
def head_health(): return {"status": "ok", "mode": "mock"}

@head_app.post("/predict")
async def head_predict(file: UploadFile = File(...)):
    name = file.filename or ""
    label = "no_cap" if "03_no_cap" in name else "cap"
    return {"label": label, "confidence": 0.99}

@gateway_app.get("/health")
def gateway_health(): return {"status": "ok", "mode": "mock"}

@gateway_app.post("/verify")
async def verify(file: UploadFile = File(...)):
    name = file.filename or ""
    image_bytes = await file.read()
    try:
        detection = requests.post("http://127.0.0.1:8001/detect",
            files={"file": (name, image_bytes, "image/png")}, timeout=2).json()
        if not detection.get("faces"):
            return {"status": "no_face", "faces": [], "mode": "mock"}
        # Le mock passe l'image entière aux prédicteurs, car crops.py n'est pas fourni ici.
        # Cette substitution ne s'applique qu'aux mocks et n'est pas une géométrie de crop.
        mask = requests.post("http://127.0.0.1:8002/predict",
            files={"file": (name, image_bytes, "image/png")}, timeout=2).json()
        head_cover = requests.post("http://127.0.0.1:8003/predict",
            files={"file": (name, image_bytes, "image/png")}, timeout=2).json()
    except requests.RequestException:
        return {"status": "ok", "mode": "mock", "faces": [{
            "box": [245, 60, 150, 190], "identity": {"name": "unknown", "similarity": 0.0},
            "mask": {"label": "no_mask", "confidence": 0.0},
            "head_cover": {"label": "no_cap", "confidence": 0.0},
            "verdict": "manual_check", "reasons": ["service_unavailable"]}]}
    identity = "unknown" if "04_unknown" in name else "staff_03"
    reasons = []
    if identity == "unknown":
        verdict, reasons = "alert", ["unknown_identity"]
    elif mask["label"] == "no_mask":
        verdict, reasons = "non_compliant", ["no_mask"]
    elif head_cover["label"] == "no_cap":
        verdict, reasons = "non_compliant", ["no_cap"]
    else:
        verdict = "compliant"
    return {"status": "ok", "mode": "mock", "faces": [{
        "box": [245, 60, 150, 190],
        "identity": {"name": identity, "similarity": 0.91 if identity != "unknown" else 0.22},
        "mask": mask,
        "head_cover": head_cover,
        "verdict": verdict, "reasons": reasons,
    }]}
