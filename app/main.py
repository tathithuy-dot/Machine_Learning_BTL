from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "mlp.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
TEST_SCORES_PATH = REPORTS_DIR / "test.json"

PIXEL_COUNT = 64
MIN_PIXEL_VALUE = 0
MAX_PIXEL_VALUE = 16

app = Flask(__name__)
_cached_model = None


def get_model():
    """Tải mô hình MLP lười (lazy load) và lưu cache cho các lần gọi sau."""
    global _cached_model
    if _cached_model is None:
        _cached_model = joblib.load(MODEL_PATH)
    return _cached_model


def validate_pixels(pixels) -> bool:
    """Kiểm tra pixels phải là danh sách 64 số nằm trong khoảng [0, 16]."""
    if not isinstance(pixels, list) or len(pixels) != PIXEL_COUNT:
        return False

    for value in pixels:
        # Trong Python, bool là lớp con của int nên cần loại trừ tường minh
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not (MIN_PIXEL_VALUE <= value <= MAX_PIXEL_VALUE):
            return False

    return True


@app.get("/")
def home():
    return render_template("home.html")


@app.get("/draw")
def draw():
    return render_template("draw.html")


@app.get("/dashboard")
def dashboard():
    scores = {}
    if TEST_SCORES_PATH.exists():
        scores = json.loads(TEST_SCORES_PATH.read_text(encoding="utf-8"))

    per_digit = []
    per_digit_path = REPORTS_DIR / "per_digit_metrics.csv"
    if per_digit_path.exists():
        per_digit = pd.read_csv(per_digit_path).to_dict(orient="records")

    quality = {}
    quality_path = REPORTS_DIR / "quality.json"
    if quality_path.exists():
        quality = json.loads(quality_path.read_text(encoding="utf-8"))

    config = {}
    config_path = PROJECT_ROOT / "models" / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))

    return render_template(
        "dashboard.html",
        scores=scores,
        per_digit=per_digit,
        quality=quality,
        config=config,
    )


@app.get("/figures/<name>")
def figure(name: str):
    return send_from_directory(REPORTS_DIR, name)


@app.post("/api/digit")
def predict():
    payload = request.get_json(silent=True)
    pixels = payload.get("pixels") if isinstance(payload, dict) else None

    if not validate_pixels(pixels):
        return jsonify(error="pixels must contain 64 numbers in [0,16]"), 400

    try:
        model = get_model()
    except FileNotFoundError:
        return jsonify(error="Train model first"), 503

    features = np.asarray(pixels, dtype=np.float64).reshape(1, PIXEL_COUNT)
    probabilities = model.predict_proba(features)[0]
    predicted_digit = int(model.classes_[probabilities.argmax()])

    return jsonify(
        digit=predicted_digit,
        probabilities=probabilities.tolist(),
    )


if __name__ == "__main__":
    app.run()