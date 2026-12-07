# Flask backend: serves the Wellness Tourism Package purchase-prediction model
import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

tourism_api = Flask("Tourism Wellness Package Predictor")

# The serialized pipeline (preprocessing + model) and its config sit next to this file
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_tourism_model_v1.joblib"
CONFIG_PATH = BASE_DIR / "model_config.json"

# Loaded once at start-up
model = joblib.load(MODEL_PATH)
config = json.loads(CONFIG_PATH.read_text())
FEATURES = config["features"]
THRESHOLD = config["threshold"]
NUMERIC = config["numeric_features"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Same light cleaning that was applied to the training data."""
    df = df.copy()
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")      # blanks -> NaN -> imputed inside the pipeline
    return df[FEATURES]


def score(df: pd.DataFrame):
    proba = model.predict_proba(prepare(df))[:, 1]
    return [{"prediction": int(p >= THRESHOLD),
             "label": "Likely to purchase" if p >= THRESHOLD else "Unlikely to purchase",
             "purchase_probability": round(float(p), 4)} for p in proba]


@tourism_api.get("/")
def home():
    return jsonify({"message": "Welcome to the Wellness Tourism Package Prediction API!", "status": "running",
                    "model": config["model_name"], "threshold": THRESHOLD})


@tourism_api.get("/health")
def health():
    return jsonify({"status": "ok"})


@tourism_api.post("/v1/predict")
def predict_purchase():
    """Online inference: ONE customer (JSON) -> purchase prediction."""
    try:
        payload = request.get_json(force=True)
        missing = [f for f in FEATURES if f not in payload]
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 400
        return jsonify(score(pd.DataFrame([{f: payload[f] for f in FEATURES}]))[0])
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@tourism_api.post("/v1/predictbatch")
def predict_purchase_batch():
    """Batch inference: CSV upload (form key 'file') -> {row_index: prediction}."""
    try:
        file = request.files.get("file")
        if file is None:
            return jsonify({"error": "No file uploaded. Send a CSV under the form key 'file'."}), 400
        batch = pd.read_csv(file)
        missing = [f for f in FEATURES if f not in batch.columns]
        if missing:
            return jsonify({"error": f"Missing columns: {missing}"}), 400
        results = score(batch)
        return jsonify({str(i): r for i, r in zip(batch.index, results)})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    tourism_api.run(host="0.0.0.0", port=7860, debug=False)
