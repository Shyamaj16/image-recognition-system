"""
helper.py
Misc helpers: secure filename handling, history storage, PDF report generation.
"""

import os
import json
import uuid
from datetime import datetime

HISTORY_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "history.json")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_FILE_SIZE_MB = 8


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_safe_filename(original_filename):
    ext = original_filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    return unique_name


def load_history():
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []


def save_history_entry(filename, prediction, confidence):
    history = load_history()
    entry = {
        "file_name": filename,
        "prediction": prediction,
        "confidence": confidence,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    history.insert(0, entry)
    history = history[:100]  # keep last 100 entries

    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    return entry


def generate_pdf_report(output_path, image_filename, prediction, confidence, timestamp, top_predictions=None):
    """Generate a simple PDF report for a single prediction using reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import cm

    c = canvas.Canvas(output_path, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 18)
    c.drawString(2 * cm, height - 2.5 * cm, "Image Recognition Report")

    c.setFont("Helvetica", 12)
    y = height - 4 * cm
    line_height = 0.9 * cm

    fields = [
        ("Uploaded Image", image_filename),
        ("Prediction", prediction),
        ("Confidence", confidence),
        ("Timestamp", timestamp),
    ]

    for label, value in fields:
        c.drawString(2 * cm, y, f"{label}: {value}")
        y -= line_height

    if top_predictions:
        y -= 0.3 * cm
        c.setFont("Helvetica-Bold", 13)
        c.drawString(2 * cm, y, "Top Predictions:")
        y -= line_height
        c.setFont("Helvetica", 11)
        for item in top_predictions:
            c.drawString(2.5 * cm, y, f"{item['class']} — {item['confidence']}")
            y -= 0.7 * cm

    c.showPage()
    c.save()
    return output_path
