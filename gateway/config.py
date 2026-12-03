"""Gateway service endpoints and validated runtime settings."""
from __future__ import annotations

import math
import os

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
