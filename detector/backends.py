"""Inference backends supported by the face detector service."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np

DETECTOR = os.environ.get("DETECTOR", "scratch").strip().lower()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CKPT = os.environ.get(
    "DETECTOR_CKPT",
    str(PROJECT_ROOT / "artifacts" / "detector" / "checkpoints" / "best.pt"),
)
CONF = os.environ.get("DETECTOR_CONF")
NMS_IOU = float(os.environ.get("DETECTOR_NMS_IOU", 0.5))
MP_MODEL = os.environ.get(
    "MEDIAPIPE_MODEL",
    str(PROJECT_ROOT / "artifacts" / "detector" / "blaze_face_short_range.tflite"),
)
MP_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)


class ScratchBackend:
    """Run the repository's scratch-trained face detector."""

    label = "scratch"

    def __init__(self, ckpt_path):
        import torch
        from detector import detector_lib as detector

        self.D = detector
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, config = detector.load_detector(ckpt_path, self.device)
        self.conf = float(CONF) if CONF else float(config.get("conf_thresh", 0.5))
        self.img_size = int(config.get("img_size", detector.IMG_SIZE))

    def detect(self, rgb):
        return self.D.detect(self.model, rgb, self.conf, NMS_IOU, self.device, self.img_size)


class MediaPipeBackend:
    """Temporary MediaPipe stand-in backend."""

    label = "mediapipe (stand-in)"

    def __init__(self, model_path=MP_MODEL, min_conf=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not os.path.exists(model_path):
            urllib.request.urlretrieve(MP_URL, model_path)
        self.mp = mp
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            min_detection_confidence=float(
                min_conf if min_conf is not None else (CONF or 0.5)
            ),
        )
        self.det = vision.FaceDetector.create_from_options(options)

    def detect(self, rgb):
        height, width = rgb.shape[:2]
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        faces = []
        for detection in self.det.detect(image).detections:
            box = detection.bounding_box
            x0, y0 = max(float(box.origin_x), 0.0), max(float(box.origin_y), 0.0)
            x1 = min(float(box.origin_x + box.width), width)
            y1 = min(float(box.origin_y + box.height), height)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            faces.append(
                {
                    "box": [
                        round(x0, 1),
                        round(y0, 1),
                        round(x1 - x0, 1),
                        round(y1 - y0, 1),
                    ],
                    "score": round(float(detection.categories[0].score), 4),
                }
            )
        return faces


def make_backend(name=DETECTOR):
    if name == "scratch":
        return ScratchBackend(CKPT)
    if name == "mediapipe":
        return MediaPipeBackend()
    raise ValueError("DETECTOR must be 'scratch' or 'mediapipe'")
