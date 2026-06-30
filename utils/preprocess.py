"""
preprocess.py
OpenCV-based image preprocessing pipeline for the Image Recognition System.
"""

import cv2
import numpy as np
from PIL import Image
import io

IMG_SIZE = 96  # MobileNetV2 input size used by this project


class PreprocessError(Exception):
    """Raised when an uploaded image cannot be preprocessed."""
    pass


def _read_image_from_bytes(file_bytes):
    """Decode raw bytes into an OpenCV BGR image, validating it is a real image."""
    try:
        pil_image = Image.open(io.BytesIO(file_bytes))
        pil_image.verify()  # verify integrity without fully decoding
    except Exception as exc:
        raise PreprocessError(f"Uploaded file is not a valid image: {exc}")

    # Re-open because verify() leaves the file pointer unusable for decoding
    pil_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    np_image = np.array(pil_image)
    bgr_image = cv2.cvtColor(np_image, cv2.COLOR_RGB2BGR)
    return bgr_image


def preprocess_image(file_bytes, img_size=IMG_SIZE, apply_denoise=True, apply_edge_enhance=False):
    """
    Full preprocessing pipeline:
      1. Decode + validate image
      2. Resize
      3. RGB conversion
      4. Gaussian blur (noise reduction)
      5. Optional edge enhancement
      6. Normalize pixel values to [0, 1]

    Returns:
        processed (np.ndarray): shape (1, img_size, img_size, 3) float32, ready for model input
        display_image (np.ndarray): RGB uint8 image (resized) suitable for saving/preview
    """
    if file_bytes is None or len(file_bytes) == 0:
        raise PreprocessError("Empty file received.")

    bgr_image = _read_image_from_bytes(file_bytes)

    # Resize
    resized = cv2.resize(bgr_image, (img_size, img_size), interpolation=cv2.INTER_AREA)

    # RGB conversion
    rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Noise reduction (light Gaussian blur)
    if apply_denoise:
        rgb_image = cv2.GaussianBlur(rgb_image, (3, 3), 0)

    # Optional edge enhancement using unsharp masking
    if apply_edge_enhance:
        blurred = cv2.GaussianBlur(rgb_image, (0, 0), sigmaX=3)
        rgb_image = cv2.addWeighted(rgb_image, 1.5, blurred, -0.5, 0)

    display_image = rgb_image.copy()

    # Normalize to [0, 1] float32
    normalized = rgb_image.astype("float32") / 255.0

    # Expand dims for batch
    processed = np.expand_dims(normalized, axis=0)

    return processed, display_image


def validate_file_extension(filename, allowed_extensions=None):
    if allowed_extensions is None:
        allowed_extensions = {"jpg", "jpeg", "png"}
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in allowed_extensions
