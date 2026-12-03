"""Evaluate mask classification on a held-out test set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

CLASS_NAMES = ["mask", "no_mask"]


def evaluate(model_path: Path, test_dir: Path, threshold: float) -> dict[str, object]:
    import tensorflow as tf

    dataset = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=(224, 224),
        batch_size=32,
        shuffle=False,
    )
    labels = np.concatenate(
        [batch_labels.numpy().reshape(-1).astype(int) for _, batch_labels in dataset]
    )
    model = tf.keras.models.load_model(model_path)
    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
    raw_scores = np.concatenate(
        [
            np.asarray(model.predict(preprocess_input(images), verbose=0)).reshape(-1)
            for images, _ in dataset
        ]
    )
    predictions = (raw_scores > threshold).astype(int)
    confidence = np.where(predictions == 1, raw_scores, 1.0 - raw_scores)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_mask": float(precision[0]),
        "recall_mask": float(recall[0]),
        "f1_mask": float(f1[0]),
        "precision_no_mask": float(precision[1]),
        "recall_no_mask": float(recall[1]),
        "f1_no_mask": float(f1[1]),
        "support": {"mask": int(support[0]), "no_mask": int(support[1])},
        "n_test": int(len(labels)),
        "threshold_no_mask": threshold,
        "low_confidence_threshold": 0.6,
        "low_confidence_count": int(np.count_nonzero(confidence < 0.6)),
        "confusion_labels": CLASS_NAMES,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared dataset root")
    parser.add_argument("--model", type=Path, required=True, help="Trained .keras model")
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold must be strictly between 0 and 1")

    report = evaluate(args.model, args.data / "test", args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
