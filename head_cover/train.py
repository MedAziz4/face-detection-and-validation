# %%writefile /content/train.py
import argparse
import os

import tensorflow as tf
from tensorflow.keras import callbacks, layers, models


IMG_HEIGHT = 224
IMG_WIDTH = 224
IMAGE_SIZE = (IMG_HEIGHT, IMG_WIDTH)
CLASS_NAMES = ["cap", "no_cap"]
BATCH_SIZE = 16


def build_model(img_height: int, img_width: int):
    inputs = layers.Input(shape=(img_height, img_width, 3))

    # Augmentation légère pour diversifier les images d'entraînement
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.05)(x)

    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(img_height, img_width, 3),
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.15)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="no_cap_score")(x)

    return models.Model(inputs, outputs), base_model


def load_dataset(directory: str, shuffle: bool):
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def training_callbacks(patience: int):
    return [
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Entraînement SurgiGuard en 224x224"
    )
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--variant", choices=["A", "B"], required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--ft-epochs", type=int, default=25)
    args = parser.parse_args()

    variant_dir = os.path.join(args.data, f"variant_{args.variant}")
    train_dir = os.path.join(variant_dir, "train")
    val_dir = os.path.join(variant_dir, "validation")
    test_dir = os.path.join(variant_dir, "test")

    for directory in (train_dir, val_dir, test_dir):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Dossier introuvable : {directory}")

    train_ds = load_dataset(train_dir, shuffle=True)
    val_ds = load_dataset(val_dir, shuffle=False)
    test_ds = load_dataset(test_dir, shuffle=False)

    model, base_model = build_model(IMG_HEIGHT, IMG_WIDTH)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    print("[PHASE 1] Entraînement de la tête...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=training_callbacks(patience=6),
    )

    print("[PHASE 2] Fine-tuning...")
    base_model.trainable = True

    fine_tune_at = max(0, len(base_model.layers) - 60)
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.ft_epochs,
        callbacks=training_callbacks(patience=6),
    )

    print("[ÉVALUATION] Test final...")
    loss, accuracy = model.evaluate(test_ds, verbose=1)
    print(f"[RÉSULTATS TEST] Loss : {loss:.4f} — Accuracy : {accuracy * 100:.2f}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    model.save(args.output)
    print(f"[SUCCÈS] Modèle sauvegardé : {args.output}")
    print("Ordre des classes : cap=0, no_cap=1")


if __name__ == "__main__":
    main()