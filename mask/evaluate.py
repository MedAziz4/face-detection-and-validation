"""Evaluate the mask classifier on a held-out test set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

CLASS_NAMES = ["mask", "no_mask"]


def score(model_path: Path, test_dir: Path):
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
        [y.numpy().reshape(-1).astype(int) for _, y in dataset]
    )
    model = tf.keras.models.load_model(model_path)
    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
    predictions = np.concatenate(
        [
            model.predict(preprocess_input(images), verbose=0).reshape(-1)
            for images, _ in dataset
        ]
    )
    clipped_predictions = np.clip(
        predictions, np.finfo(np.float32).eps, 1 - np.finfo(np.float32).eps
    )
    test_loss = -np.mean(
        labels * np.log(clipped_predictions)
        + (1 - labels) * np.log1p(-clipped_predictions)
    )
    predicted_labels = (predictions > 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted_labels, labels=[0, 1], zero_division=0
    )
    return {
        "test_loss": float(test_loss),
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "precision_mask": float(precision[0]),
        "recall_mask": float(recall[0]),
        "f1_mask": float(f1[0]),
        "precision_no_mask": float(precision[1]),
        "recall_no_mask": float(recall[1]),
        "f1_no_mask": float(f1[1]),
        "n_test": int(len(labels)),
        "confusion_labels": CLASS_NAMES,
        "confusion_matrix": confusion_matrix(
            labels, predicted_labels, labels=[0, 1]
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = score(args.model, args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
