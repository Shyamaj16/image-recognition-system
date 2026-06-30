"""
train.py
Training pipeline for the Image Recognition System.

Uses MobileNetV2 transfer learning. Supports two dataset modes:
  1. CIFAR-10 (built into Keras, downloaded automatically) -- DATASET_MODE = "cifar10"
  2. Custom dataset folder structure under dataset/train, dataset/validation, dataset/test
     -- DATASET_MODE = "custom"

Usage:
    python train.py
    python train.py --dataset custom
    python train.py --epochs 15 --fine-tune-epochs 5
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend for servers/containers
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score

IMG_SIZE = 96
BATCH_SIZE = 32
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

CIFAR10_CLASSES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]


def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_model(num_classes, img_size=IMG_SIZE):
    """Build a MobileNetV2 transfer-learning classifier."""
    base_model = MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze for initial training phase

    inputs = Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    return model, base_model


def load_cifar10_data():
    """Load CIFAR-10 via Keras datasets API and resize to IMG_SIZE on the fly using tf.data."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    # carve a validation split out of the training set
    val_split = int(0.1 * len(x_train))
    x_val, y_val = x_train[:val_split], y_train[:val_split]
    x_train, y_train = x_train[val_split:], y_train[val_split:]

    def make_dataset(x, y, training=False):
        ds = tf.data.Dataset.from_tensor_slices((x, y))

        def _prep(image, label):
            image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
            image = tf.cast(image, tf.float32) / 255.0
            if training:
                image = tf.image.random_flip_left_right(image)
                image = tf.image.random_brightness(image, max_delta=0.1)
            label = tf.one_hot(label, depth=10)
            return image, label

        ds = ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            ds = ds.shuffle(2000)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = make_dataset(x_train, y_train, training=True)
    val_ds = make_dataset(x_val, y_val, training=False)
    test_ds = make_dataset(x_test, y_test, training=False)

    return train_ds, val_ds, test_ds, CIFAR10_CLASSES, (x_test, y_test)


def load_custom_data():
    """Load a custom dataset using ImageDataGenerator with the documented folder structure."""
    train_dir = os.path.join(DATASET_DIR, "train")
    val_dir = os.path.join(DATASET_DIR, "validation")
    test_dir = os.path.join(DATASET_DIR, "test")

    for d in (train_dir, val_dir, test_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(
                f"Custom dataset directory missing: {d}. "
                f"Expected dataset/train, dataset/validation, dataset/test each with class subfolders."
            )

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    eval_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_flow = train_gen.flow_from_directory(
        train_dir, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, class_mode="categorical"
    )
    val_flow = eval_gen.flow_from_directory(
        val_dir, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, class_mode="categorical"
    )
    test_flow = eval_gen.flow_from_directory(
        test_dir, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False
    )

    class_indices = train_flow.class_indices
    classes = [None] * len(class_indices)
    for name, idx in class_indices.items():
        classes[idx] = name

    return train_flow, val_flow, test_flow, classes


def plot_history(history, fine_tune_history=None):
    acc = history.history.get("accuracy", []) + (fine_tune_history.history.get("accuracy", []) if fine_tune_history else [])
    val_acc = history.history.get("val_accuracy", []) + (fine_tune_history.history.get("val_accuracy", []) if fine_tune_history else [])
    loss = history.history.get("loss", []) + (fine_tune_history.history.get("loss", []) if fine_tune_history else [])
    val_loss = history.history.get("val_loss", []) + (fine_tune_history.history.get("val_loss", []) if fine_tune_history else [])

    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, acc, label="Training Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.legend(loc="lower right")
    plt.title("Accuracy over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_graph.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.legend(loc="upper right")
    plt.title("Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_graph.png"))
    plt.close()


def evaluate_and_report(model, test_data, classes, is_tf_dataset=True, raw_test=None):
    print("\nEvaluating on test set...")

    if is_tf_dataset:
        y_true = []
        y_pred = []
        for images, labels in test_data:
            preds = model.predict(images, verbose=0)
            y_pred.extend(np.argmax(preds, axis=1))
            y_true.extend(np.argmax(labels.numpy(), axis=1))
    else:
        test_data.reset()
        preds = model.predict(test_data, verbose=0)
        y_pred = np.argmax(preds, axis=1)
        y_true = test_data.classes

    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    accuracy = report["accuracy"]

    metrics = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
    }

    print(json.dumps(metrics, indent=2))

    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the Image Recognition System model.")
    parser.add_argument("--dataset", choices=["cifar10", "custom"], default="cifar10",
                         help="Which dataset to train on (default: cifar10)")
    parser.add_argument("--epochs", type=int, default=8, help="Initial training epochs (frozen base)")
    parser.add_argument("--fine-tune-epochs", type=int, default=4, help="Fine-tuning epochs (unfrozen top layers)")
    args = parser.parse_args()

    ensure_dirs()

    print(f"Dataset mode: {args.dataset}")
    is_tf_dataset = args.dataset == "cifar10"

    if args.dataset == "cifar10":
        train_data, val_data, test_data, classes, _ = load_cifar10_data()
    else:
        train_data, val_data, test_data, classes = load_custom_data()

    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}")

    model, base_model = build_model(num_classes)
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]

    print("\n=== Phase 1: Training top layers (base frozen) ===")
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    print("\n=== Phase 2: Fine-tuning (unfreezing top of MobileNetV2) ===")
    base_model.trainable = True
    # Freeze all but the last 30 layers for fine-tuning
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(optimizer=Adam(learning_rate=1e-5), loss="categorical_crossentropy", metrics=["accuracy"])

    fine_tune_history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.fine_tune_epochs,
        callbacks=callbacks,
    )

    plot_history(history, fine_tune_history)

    evaluate_and_report(model, test_data, classes, is_tf_dataset=is_tf_dataset)

    # Save model + labels
    model_path = os.path.join(MODEL_DIR, "model.h5")
    model.save(model_path)
    print(f"\nModel saved to {model_path}")

    labels_path = os.path.join(MODEL_DIR, "labels.json")
    with open(labels_path, "w") as f:
        json.dump(classes, f, indent=2)
    print(f"Labels saved to {labels_path}")

    print("\nTraining complete. Graphs saved to outputs/, metrics saved to outputs/metrics.json")


if __name__ == "__main__":
    main()
