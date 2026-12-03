"""Entraîne A ou B avec la recette MobileNetV2 du plan v2."""
from __future__ import annotations
import argparse
from pathlib import Path

SIZE, SEED = (224, 224), 37
CLASS_NAMES = ["cap", "no_cap"]

def build_model():
    import tensorflow as tf
    base = tf.keras.applications.MobileNetV2(input_shape=(*SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input((*SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(.3)(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="no_cap_score")(x)
    model = tf.keras.Model(inputs, output)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    return model

def main():
    import tensorflow as tf
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--variant", choices=["A", "B"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=15)
    a = p.parse_args()
    root = a.data / f"variant_{a.variant}"
    train = tf.keras.utils.image_dataset_from_directory(root / "train", label_mode="binary",
        class_names=CLASS_NAMES, image_size=SIZE, batch_size=16, shuffle=True, seed=SEED)
    val = tf.keras.utils.image_dataset_from_directory(root / "validation", label_mode="binary",
        class_names=CLASS_NAMES, image_size=SIZE, batch_size=16, shuffle=False)
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(.05),
        tf.keras.layers.RandomZoom(.08), tf.keras.layers.RandomContrast(.1)])
    prep = tf.keras.applications.mobilenet_v2.preprocess_input
    train = train.map(lambda x, y: (prep(aug(x, training=True)), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val = val.map(lambda x, y: (prep(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    model = build_model()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    model.fit(train, validation_data=val, epochs=min(max(a.epochs, 1), 15),
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)])
    model.save(a.output)
    print(f"Saved {a.output}. Label order: cap=0, no_cap=1; score > 0.5 means no_cap.")

if __name__ == "__main__": main()
