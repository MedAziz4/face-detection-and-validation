"""Comparaison A/B sur le test set partagé."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

def score(model_path: Path, test_dir: Path):
    import tensorflow as tf
    ds = tf.keras.utils.image_dataset_from_directory(test_dir, label_mode="binary",
        class_names=["cap", "no_cap"], image_size=(224, 224), batch_size=32, shuffle=False)
    y = np.concatenate([labels.numpy().reshape(-1).astype(int) for _, labels in ds])
    model = tf.keras.models.load_model(model_path)
    ds = tf.keras.utils.image_dataset_from_directory(test_dir, label_mode="binary",
        class_names=["cap", "no_cap"], image_size=(224, 224), batch_size=32, shuffle=False)
    prep = tf.keras.applications.mobilenet_v2.preprocess_input
    raw = np.concatenate([model.predict(prep(images), verbose=0).reshape(-1) for images, _ in ds])
    pred = (raw > .5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "precision_cap": float(precision[0]),
        "recall_cap": float(recall[0]), "f1_cap": float(f1[0]), "precision_no_cap": float(precision[1]),
        "recall_no_cap": float(recall[1]), "f1_no_cap": float(f1[1]), "n_test": int(len(y)),
        "confusion_labels": ["cap", "no_cap"], "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model-A", type=Path, required=True)
    p.add_argument("--model-B", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = {"A_face_crop": score(a.model_A, a.data / "variant_A" / "test"),
        "B_head_crop": score(a.model_B, a.data / "variant_B" / "test"),
        "protocol": "same subject split, image IDs and labels; sigmoid score maps to no_cap"}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__": main()
