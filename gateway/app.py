"""HTTP API for face verification through the gateway."""
from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

import crops
from gateway.clients import (
    ServiceCallError,
    classifier_prediction,
    identity_prediction,
    post_json,
    validate_detection,
)
from gateway.config import DETECTOR_URL, HEAD_COVER_URL, MASK_URL
from gateway.decisions import decide_verdict

logger = logging.getLogger(__name__)

app = FastAPI(title="Hospital access gateway", version="1.0.0")


def _encode_crop(rgb_crop: np.ndarray) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(rgb_crop).save(stream, format="PNG")
    return stream.getvalue()


def _verify_face(
    rgb: np.ndarray, box: list[float], detector_score: float
) -> dict[str, Any]:
    try:
        face = crops.face_crop(rgb, box)
        head = crops.head_crop(rgb, box)
        if face.size == 0 or head.size == 0:
            raise ValueError("Crop is empty.")
    except (IndexError, TypeError, ValueError) as exc:
        logger.exception("Unable to create a crop for a detected face.")
        return {
            "box": box,
            "detector_confidence": detector_score,
            "identity": {"name": "unknown", "similarity": 0.0},
            "mask": {"label": "unavailable", "confidence": 0.0},
            "head_cover": {"label": "unavailable", "confidence": 0.0},
            "verdict": "manual_check",
            "reasons": ["crop_unavailable"],
        }

    face_bytes = _encode_crop(face)
    head_bytes = _encode_crop(head)
    identity_result: dict[str, Any] | None = None
    mask_result: dict[str, Any] | None = None
    head_cover_result: dict[str, Any] | None = None

    with ThreadPoolExecutor(max_workers=3) as executor:
        identity_future = executor.submit(identity_prediction, face)
        mask_future = executor.submit(
            classifier_prediction, MASK_URL, face_bytes, "face.png", {"mask", "no_mask"}
        )
        head_future = executor.submit(
            classifier_prediction,
            HEAD_COVER_URL,
            head_bytes,
            "head.png",
            {"cap", "no_cap"},
        )
        try:
            identity_result = identity_future.result()
        except (ImportError, OSError, RuntimeError, TypeError, ValueError):
            identity_result = None
        try:
            mask_result = mask_future.result()
        except ServiceCallError:
            logger.exception("Mask service failed after retry.")
        try:
            head_cover_result = head_future.result()
        except ServiceCallError:
            logger.exception("Head-cover service failed after retry.")

    verdict, reasons = decide_verdict(identity_result, mask_result, head_cover_result)
    return {
        "box": box,
        "detector_confidence": detector_score,
        "identity": identity_result or {"name": "unknown", "similarity": 0.0},
        "mask": mask_result or {"label": "unavailable", "confidence": 0.0},
        "head_cover": head_cover_result or {"label": "unavailable", "confidence": 0.0},
        "verdict": verdict,
        "reasons": reasons,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "gateway"}


@app.post("/verify")
def verify(file: UploadFile = File(...)) -> dict[str, Any]:
    image_bytes = file.file.read()
    try:
        rgb = crops.bytes_to_rgb(image_bytes)
    except (OSError, ValueError) as exc:
        raise HTTPException(400, "invalid_image") from exc

    filename = file.filename or "image.png"
    try:
        detection = post_json(DETECTOR_URL, image_bytes, filename)
        faces = validate_detection(detection)
    except ServiceCallError as exc:
        logger.exception("Detector service failed or returned an invalid response.")
        raise HTTPException(502, "detector_unavailable") from exc

    if not faces:
        return {"status": "no_face", "faces": []}

    results = [_verify_face(rgb, box, score) for box, score in faces]
    return {"status": "ok", "faces": results}
