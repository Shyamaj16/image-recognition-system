"""
predict.py
Standalone CLI script to run a prediction on a single image file using the
trained model. Useful for testing outside the Flask app.

Usage:
    python predict.py path/to/image.jpg
"""

import sys
import json
import numpy as np

from utils.preprocess import preprocess_image, PreprocessError
from utils.model_loader import get_model, get_labels, is_model_available


def predict_image(file_path, top_k=5):
    if not is_model_available():
        raise FileNotFoundError("Trained model not found. Run train.py first.")

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    try:
        processed, _ = preprocess_image(file_bytes)
    except PreprocessError as e:
        raise ValueError(str(e))

    model = get_model()
    labels = get_labels()

    predictions = model.predict(processed, verbose=0)[0]
    top_indices = np.argsort(predictions)[::-1][:top_k]

    top_predictions = [
        {"class": labels[i], "confidence": f"{predictions[i] * 100:.2f}%"}
        for i in top_indices
    ]

    result = {
        "prediction": labels[top_indices[0]],
        "confidence": f"{predictions[top_indices[0]] * 100:.2f}%",
        "top_predictions": top_predictions,
    }

    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    try:
        output = predict_image(image_path)
        print(json.dumps(output, indent=2))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        sys.exit(1)
