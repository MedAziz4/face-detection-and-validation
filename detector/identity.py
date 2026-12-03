"""Local identity enrollment, database management, and matching API."""
from __future__ import annotations

import json
import os

import numpy as np

from detector.embeddings import EMB_SIZE, embed, embed_batch, get_model, preprocess

DEFAULT_THRESHOLD = 0.55
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get(
    "STAFF_DB",
    os.path.join(PROJECT_ROOT, "data", "identity", "staff_db.npz"),
)

_db = None


def _empty_db():
    return {
        "names": np.array([], dtype="<U64"),
        "embs": np.zeros((0, 512), np.float32),
        "threshold": float(os.environ.get("IDENTITY_THRESHOLD", DEFAULT_THRESHOLD)),
    }


def load_db(path=None):
    global _db, DB_PATH
    if path:
        DB_PATH = path
    if os.path.exists(DB_PATH):
        stored = np.load(DB_PATH, allow_pickle=False)
        _db = {
            "names": stored["names"].astype("<U64"),
            "embs": stored["embs"].astype(np.float32),
            "threshold": (
                float(stored["threshold"]) if "threshold" in stored else DEFAULT_THRESHOLD
            ),
        }
        if "IDENTITY_THRESHOLD" in os.environ:
            _db["threshold"] = float(os.environ["IDENTITY_THRESHOLD"])
    else:
        _db = _empty_db()
    return _db


def _get_db():
    return _db if _db is not None else load_db()


def save_db(path=None):
    output_path = path or DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    database = _get_db()
    np.savez(
        output_path,
        names=database["names"],
        embs=database["embs"],
        threshold=np.float32(database["threshold"]),
    )
    return output_path


def enroll(name, face_crops, save=True):
    """Enroll multiple face crops for one consenting identity."""
    database = _get_db()
    embeddings = embed_batch(list(face_crops))
    database["names"] = np.concatenate(
        [database["names"], np.array([name] * len(embeddings), dtype="<U64")]
    )
    database["embs"] = np.concatenate([database["embs"], embeddings]).astype(np.float32)
    if save:
        save_db()
    return len(embeddings)


def delete_person(name, save=True):
    """Remove all stored embeddings for one person."""
    database = _get_db()
    keep = database["names"] != name
    removed = int((~keep).sum())
    database["names"], database["embs"] = database["names"][keep], database["embs"][keep]
    if save:
        save_db()
    return removed


def list_people():
    names, counts = np.unique(_get_db()["names"], return_counts=True)
    return dict(zip(names.tolist(), counts.tolist()))


def set_threshold(threshold, save=True):
    _get_db()["threshold"] = float(threshold)
    if save:
        save_db()


def get_threshold():
    return float(_get_db()["threshold"])


def identify_embedding(embedding):
    database = _get_db()
    if len(database["embs"]) == 0:
        return {"name": "unknown", "similarity": 0.0}
    similarities = database["embs"] @ embedding
    best_per_name = {}
    for name, similarity in zip(database["names"], similarities):
        if similarity > best_per_name.get(name, -2.0):
            best_per_name[name] = float(similarity)
    name, similarity = max(best_per_name.items(), key=lambda item: item[1])
    if similarity < database["threshold"]:
        name = "unknown"
    return {"name": str(name), "similarity": round(float(similarity), 4)}


def identify(face_crop):
    """Identify a face crop against the locally enrolled staff database."""
    return identify_embedding(embed(face_crop))


def tune_threshold(genuine_scores, impostor_scores, max_far=0.01):
    """Select thresholds from genuine/impostor similarity scores."""
    genuine = np.asarray(genuine_scores, float)
    impostor = np.asarray(impostor_scores, float)
    candidates = np.unique(np.concatenate([genuine, impostor, [DEFAULT_THRESHOLD]]))
    best_balanced, balanced_threshold = -1, DEFAULT_THRESHOLD
    far_threshold = None
    for threshold in candidates:
        true_accept_rate = (genuine >= threshold).mean() if len(genuine) else 0.0
        false_accept_rate = (impostor >= threshold).mean() if len(impostor) else 0.0
        balanced_accuracy = 0.5 * (true_accept_rate + (1 - false_accept_rate))
        if balanced_accuracy > best_balanced:
            best_balanced, balanced_threshold = balanced_accuracy, float(threshold)
        if far_threshold is None and false_accept_rate <= max_far:
            far_threshold = float(threshold)
    far_threshold = far_threshold if far_threshold is not None else float(candidates.max())
    return {
        "threshold_far": far_threshold,
        "tar_at_far": float((genuine >= far_threshold).mean()) if len(genuine) else 0.0,
        "far_at_far": float((impostor >= far_threshold).mean()) if len(impostor) else 0.0,
        "threshold_balanced": balanced_threshold,
        "balanced_acc": float(best_balanced),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {"db": DB_PATH, "people": list_people(), "threshold": get_threshold()},
            indent=2,
        )
    )
