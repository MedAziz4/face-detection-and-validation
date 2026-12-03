"""Orchestrate face detection, identity, mask, and head-cover services."""
from __future__ import annotations

import io
import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

import crops
from detector import identity

logger = logging.getLogger(__name__)
_IDENTITY_LOCK = threading.Lock()

DETECTOR_URL = os.getenv("DETECTOR_URL", "http://127.0.0.1:8001/detect")
MASK_URL = os.getenv("MASK_URL", "http://127.0.0.1:8002/predict")
HEAD_COVER_URL = os.getenv("HEAD_COVER_URL", "http://127.0.0.1:8003/predict")
try:
    SERVICE_TIMEOUT = float(os.getenv("GATEWAY_SERVICE_TIMEOUT", "5"))
    CONFIDENCE_THRESHOLD = float(os.getenv("GATEWAY_CONFIDENCE_THRESHOLD", "0.6"))
except ValueError as exc:
    raise ValueError("Gateway timeout and confidence settings must be numeric.") from exc
if not math.isfinite(SERVICE_TIMEOUT) or SERVICE_TIMEOUT <= 0:
    raise ValueError("GATEWAY_SERVICE_TIMEOUT must be finite and greater than zero.")
if not math.isfinite(CONFIDENCE_THRESHOLD) or not 0.0 <= CONFIDENCE_THRESHOLD <= 1.0:
    raise ValueError("GATEWAY_CONFIDENCE_THRESHOLD must be finite and in [0, 1].")

app = FastAPI(title="Hospital access gateway", version="1.0.0")


class ServiceCallError(RuntimeError):
    """A downstream service failed or returned a malformed response."""


def _post_json(url: str, image_bytes: bytes, filename: str) -> dict[str, Any]:
    try:
        response = requests.post(
            url,
            files={"file": (filename, image_bytes, "image/png")},
            timeout=(SERVICE_TIMEOUT, SERVICE_TIMEOUT),
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise ServiceCallError("Downstream request failed.") from exc
    if not isinstance(payload, dict):
        raise ServiceCallError("Downstream service returned a non-object response.")
    return payload


def _validate_detection(payload: dict[str, Any]) -> list[tuple[list[float], float]]:
    faces = payload.get("faces")
    if not isinstance(faces, list):
        raise ServiceCallError("Detector response has no valid faces list.")
    parsed: list[tuple[list[float], float]] = []
    for face in faces:
        if not isinstance(face, dict):
            raise ServiceCallError("Detector response contains an invalid face.")
        box = face.get("box")
        score = face.get("score")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ServiceCallError("Detector response contains an invalid box.")
        try:
            values = [float(value) for value in box]
            confidence = float(score)
        except (TypeError, ValueError) as exc:
            raise ServiceCallError("Detector response contains non-numeric values.") from exc
        if (
            not all(math.isfinite(value) for value in values)
            or values[2] <= 0
            or values[3] <= 0
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ServiceCallError("Detector response contains out-of-range values.")
        parsed.append((values, confidence))
    return parsed


def _encode_crop(rgb_crop: np.ndarray) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(rgb_crop).save(stream, format="PNG")
    return stream.getvalue()


def _classifier_prediction(
    url: str, image_bytes: bytes, filename: str, allowed_labels: set[str]
) -> dict[str, Any]:
    last_error: ServiceCallError | None = None
    for attempt in range(2):
        try:
            result = _post_json(url, image_bytes, filename)
            label = result.get("label")
            confidence = float(result.get("confidence"))
            if (
                label not in allowed_labels
                or not math.isfinite(confidence)
                or not 0.0 <= confidence <= 1.0
            ):
                raise ServiceCallError("Classifier response is invalid.")
            if confidence >= CONFIDENCE_THRESHOLD or attempt == 1:
                return {"label": label, "confidence": confidence}
        except (ServiceCallError, TypeError, ValueError) as exc:
            last_error = exc if isinstance(exc, ServiceCallError) else ServiceCallError(
                "Classifier response is invalid."
            )
            if attempt == 1:
                raise last_error from exc
    if last_error is not None:
        raise last_error
    raise ServiceCallError("Classifier retry did not produce a response.")


def _identity_prediction(face_crop: np.ndarray) -> dict[str, Any]:
    try:
        with _IDENTITY_LOCK:
            result = identity.identify(face_crop)
        if not isinstance(result, dict):
            raise ValueError("Identity module returned a non-object result.")
        name = result.get("name")
        similarity = float(result.get("similarity"))
        if (
            not isinstance(name, str)
            or not name
            or not math.isfinite(similarity)
            or not -1.0 <= similarity <= 1.0
        ):
            raise ValueError("Identity module returned an invalid result.")
        return {"name": name, "similarity": similarity}
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        logger.exception("Identity matching failed.")
        raise


def decide_verdict(
    identity_result: dict[str, Any] | None,
    mask_result: dict[str, Any] | None,
    head_cover_result: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if identity_result is None:
        reasons.append("identity_unavailable")
    elif identity_result["name"] == "unknown":
        reasons.append("unknown_identity")

    for key, result, missing_label in (
        ("mask", mask_result, "no_mask"),
        ("head_cover", head_cover_result, "no_cap"),
    ):
        if result is None:
            reasons.append(f"{key}_unavailable")
        elif result["confidence"] < CONFIDENCE_THRESHOLD:
            reasons.append(f"low_{key}_confidence")
        elif result["label"] == missing_label:
            reasons.append(missing_label)

    if any("unavailable" in reason or reason.startswith("low_") for reason in reasons):
        return "manual_check", reasons
    if "unknown_identity" in reasons:
        return "alert", reasons
    if "no_mask" in reasons or "no_cap" in reasons:
        return "non_compliant", reasons
    return "compliant", reasons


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
        identity_future = executor.submit(_identity_prediction, face)
        mask_future = executor.submit(
            _classifier_prediction, MASK_URL, face_bytes, "face.png", {"mask", "no_mask"}
        )
        head_future = executor.submit(
            _classifier_prediction,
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
        detection = _post_json(DETECTOR_URL, image_bytes, filename)
        faces = _validate_detection(detection)
    except ServiceCallError as exc:
        logger.exception("Detector service failed or returned an invalid response.")
        raise HTTPException(502, "detector_unavailable") from exc

    if not faces:
        return {"status": "no_face", "faces": []}

    results = [_verify_face(rgb, box, score) for box, score in faces]
    return {"status": "ok", "faces": results}
