"""Train a frozen MobileNetV2 mask classifier from prepared face crops."""
from __future__ import annotations

import argparse
from pathlib import Path

SIZE, SEED = (224, 224), 37
CLASS_NAMES = ["mask", "no_mask"]


def build_model():
    import tensorflow as tf

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input((*SIZE, 3))
    features = base(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="no_mask_score")(features)
    model = tf.keras.Model(inputs, output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    import tensorflow as tf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared dataset root")
    parser.add_argument("--output", type=Path, required=True, help="Output .keras model path")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 15:
        parser.error("--epochs must be between 1 and 15")

    train = tf.keras.utils.image_dataset_from_directory(
        args.data / "train",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=SIZE,
        batch_size=16,
        shuffle=True,
        seed=SEED,
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        args.data / "validation",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=SIZE,
        batch_size=16,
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
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            )
        ],
    )
    model.save(args.output)
    print(f"Saved {args.output}. Labels: mask=0, no_mask=1; score > 0.5 means no_mask.")


if __name__ == "__main__":
    main()
