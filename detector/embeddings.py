"""FaceNet loading and face-crop embedding generation."""
from __future__ import annotations

import numpy as np

EMB_SIZE = 160
_model = None
_device = None


def get_model(device=None):
    global _model, _device
    if _model is None:
        import torch
        from facenet_pytorch import InceptionResnetV1

        _device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _model = InceptionResnetV1(pretrained="vggface2").eval().to(_device)
    return _model


def preprocess(face_crop):
    """Convert an RGB face crop to the normalized FaceNet tensor layout."""
    import cv2

    face = np.asarray(face_crop)
    if face.dtype != np.uint8:
        face = np.clip(face, 0, 255).astype(np.uint8)
    if face.ndim == 2:
        face = np.stack([face] * 3, -1)
    face = cv2.resize(face, (EMB_SIZE, EMB_SIZE), interpolation=cv2.INTER_LINEAR)
    normalized = (face.astype(np.float32) - 127.5) / 128.0
    return normalized.transpose(2, 0, 1)


def embed_batch(face_crops, batch_size=32):
    """Return normalized 512-dimensional embeddings for RGB face crops."""
    import torch

    model = get_model()
    embeddings = []
    for start in range(0, len(face_crops), batch_size):
        batch = torch.from_numpy(
            np.stack([preprocess(face) for face in face_crops[start:start + batch_size]])
        ).to(_device)
        with torch.no_grad():
            result = model(batch).cpu().numpy().astype(np.float32)
        embeddings.append(result)
    if not embeddings:
        return np.zeros((0, 512), np.float32)
    result = np.concatenate(embeddings)
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-9)


def embed(face_crop):
    return embed_batch([face_crop])[0]
