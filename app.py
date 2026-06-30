"""
app.py
Flask application for the Image Recognition System.

Routes:
    GET  /            -> main page
    POST /predict      -> run prediction on an uploaded image
    GET  /history       -> JSON prediction history
    GET  /report/<id>   -> download PDF report for a prediction
    GET  /health         -> simple health check
"""

import os
import uuid
import traceback
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory, url_for
from flask_cors import CORS
from werkzeug.utils import secure_filename

from utils.preprocess import preprocess_image, PreprocessError
from utils.model_loader import get_model, get_labels, is_model_available
from utils.helper import allowed_file, generate_safe_filename, save_history_entry, load_history, generate_pdf_report, MAX_FILE_SIZE_MB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
REPORTS_FOLDER = os.path.join(BASE_DIR, "outputs", "reports")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)

app = Flask(__name__)
CORS(app)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_MB * 1024 * 1024  # in bytes

CONFIDENCE_THRESHOLD = 0.15  # below this, treat top prediction as "not confidently classified"

# in-memory cache of last predictions so /report/<id> can regenerate PDFs
_last_predictions = {}


@app.route("/")
def index():
    return render_template("index.html", model_ready=is_model_available())


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_ready": is_model_available()})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use form field name 'image'."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Allowed: JPG, JPEG, PNG."}), 400

    if not is_model_available():
        return jsonify({"error": "Model is not trained yet. Please run train.py first."}), 503

    try:
        file_bytes = file.read()

        try:
            processed, display_image = preprocess_image(file_bytes)
        except PreprocessError as e:
            return jsonify({"error": str(e)}), 400

        model = get_model()
        labels = get_labels()

        predictions = model.predict(processed, verbose=0)[0]
        top_k = min(5, len(labels))
        top_indices = np.argsort(predictions)[::-1][:top_k]

        top_predictions = [
            {"class": labels[i], "confidence": f"{predictions[i] * 100:.2f}%"}
            for i in top_indices
        ]

        best_idx = top_indices[0]
        best_confidence = float(predictions[best_idx])

        if best_confidence < CONFIDENCE_THRESHOLD:
            prediction_label = "Unknown / Not confidently classified"
        else:
            prediction_label = labels[best_idx]

        confidence_str = f"{best_confidence * 100:.2f}%"

        # Save uploaded image for preview/history
        safe_name = generate_safe_filename(secure_filename(file.filename))
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
        with open(save_path, "wb") as f:
            f.write(file_bytes)

        entry = save_history_entry(safe_name, prediction_label, confidence_str)
        prediction_id = uuid.uuid4().hex
        _last_predictions[prediction_id] = {
            "image_filename": safe_name,
            "prediction": prediction_label,
            "confidence": confidence_str,
            "timestamp": entry["timestamp"],
            "top_predictions": top_predictions,
        }

        return jsonify({
            "prediction": prediction_label,
            "confidence": confidence_str,
            "top_predictions": top_predictions,
            "image_url": url_for("static", filename=f"uploads/{safe_name}"),
            "prediction_id": prediction_id,
            "timestamp": entry["timestamp"],
        })

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"An unexpected error occurred while processing the image: {exc}"}), 500


@app.route("/history")
def history():
    return jsonify(load_history())


@app.route("/report/<prediction_id>")
def report(prediction_id):
    data = _last_predictions.get(prediction_id)
    if data is None:
        return jsonify({"error": "Report not found. It may have expired (server restarted)."}), 404

    report_filename = f"report_{prediction_id}.pdf"
    report_path = os.path.join(REPORTS_FOLDER, report_filename)

    generate_pdf_report(
        report_path,
        image_filename=data["image_filename"],
        prediction=data["prediction"],
        confidence=data["confidence"],
        timestamp=data["timestamp"],
        top_predictions=data["top_predictions"],
    )

    return send_from_directory(REPORTS_FOLDER, report_filename, as_attachment=True)


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": f"File too large. Maximum size is {MAX_FILE_SIZE_MB}MB."}), 413


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Route not found."}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
