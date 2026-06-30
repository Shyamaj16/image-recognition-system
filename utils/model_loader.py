"""
model_loader.py
Loads the trained Keras model and class labels, caching the model in memory
so it is only loaded once per process.
"""

import os
import json
import threading

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model.h5")
LABELS_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "labels.json")

_model = None
_labels = None
_lock = threading.Lock()


def get_labels():
    global _labels
    if _labels is None:
        if not os.path.exists(LABELS_PATH):
            raise FileNotFoundError(
                f"Labels file not found at {LABELS_PATH}. Run train.py first."
            )
        with open(LABELS_PATH, "r") as f:
            _labels = json.load(f)
    return _labels


def get_model():
    """Lazily load and cache the trained model (thread-safe)."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                # Import tensorflow here to avoid slowing down app startup
                # for routes that don't need it (and to keep import errors local).
                import tensorflow as tf

                if not os.path.exists(MODEL_PATH):
                    raise FileNotFoundError(
                        f"Model file not found at {MODEL_PATH}. Run train.py first "
                        f"to train and save the model."
                    )
                _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def is_model_available():
    return os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)
