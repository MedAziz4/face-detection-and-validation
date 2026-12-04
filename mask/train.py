"""Train a MobileNetV2 mask/no-mask classifier from face-crop folders."""
from __future__ import annotations

import argparse
from pathlib import Path

SIZE, SEED = (224, 224), 37
CLASS_NAMES = ["mask", "no_mask"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def build_model():
    import tensorflow as tf

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input((*SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="no_mask_score")(x)
    model = tf.keras.Model(inputs, output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def image_count(folder: Path) -> int:
    return sum(
        1
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def class_weights(train_dir: Path) -> dict[int, float]:
    counts = [image_count(train_dir / name) for name in CLASS_NAMES]
    if any(count == 0 for count in counts):
        raise ValueError(f"Both classes need training images under {train_dir}.")
    total = sum(counts)
    return {index: total / (len(counts) * count) for index, count in enumerate(counts)}


def main():
    import tensorflow as tf

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Folder containing train/ and validation/.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    root = args.data
    train_dir, validation_dir = root / "train", root / "validation"
    weights = class_weights(train_dir)
    for class_name in CLASS_NAMES:
        if image_count(validation_dir / class_name) == 0:
            raise ValueError(f"Validation class folder is empty: {validation_dir / class_name}")

    train = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=SIZE,
        batch_size=args.batch_size,
        shuffle=True,
        seed=SEED,
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        validation_dir,
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=SIZE,
        batch_size=args.batch_size,
        shuffle=False,
    )
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.08),
            tf.keras.layers.RandomContrast(0.1),
        ]
    )
    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
    train = train.map(
        lambda images, labels: (preprocess_input(augmentation(images, training=True)), labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)
    validation = validation.map(
        lambda images, labels: (preprocess_input(images), labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    model = build_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.fit(
        train,
        validation_data=validation,
        epochs=max(args.epochs, 1),
        class_weight=weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            )
        ],
    )
    model.save(args.output)
    print(f"Saved {args.output}. Label order: mask=0, no_mask=1.")


if __name__ == "__main__":
    main()
