"""Validated calls to detector, classifier, and identity services."""
from __future__ import annotations

import logging
import math
import threading
from typing import Any

import numpy as np
import requests

from detector import identity
from gateway.config import (
    CONFIDENCE_THRESHOLD,
    HEAD_COVER_URL,
    MASK_URL,
    SERVICE_TIMEOUT,
)

logger = logging.getLogger(__name__)
_IDENTITY_LOCK = threading.Lock()


class ServiceCallError(RuntimeError):
    """A downstream service failed or returned a malformed response."""


def post_json(url: str, image_bytes: bytes, filename: str) -> dict[str, Any]:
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


def validate_detection(payload: dict[str, Any]) -> list[tuple[list[float], float]]:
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


def classifier_prediction(
    url: str, image_bytes: bytes, filename: str, allowed_labels: set[str]
) -> dict[str, Any]:
    last_error: ServiceCallError | None = None
    for attempt in range(2):
        try:
            result = post_json(url, image_bytes, filename)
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


def identity_prediction(face_crop: np.ndarray) -> dict[str, Any]:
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


