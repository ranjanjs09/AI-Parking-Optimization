"""
app.py
--------
Module 2 + 3: Backend + Dashboard + Prediction server.

Ye Flask server ye kaam karta hai:
    1. Welcome page serve karta hai at / and dashboard at /dashboard
    2. GET/POST /api/status   -> current occupancy status
    3. GET/POST /api/predict  -> future ("N min baad") predicted status
       (predict_availability.py --push_to_dashboard isko POST karta hai)

HOW TO RUN:
    python app.py

Phir browser me kholo: http://localhost:5001
(port 5000 nahi - macOS AirPlay Receiver usse clash karta hai)
"""

from flask import Flask, jsonify, request, send_from_directory
from datetime import datetime
import os
import json
import threading

app = Flask(__name__, static_folder="static")

STATUS_FILE = os.path.join(os.path.dirname(__file__), "parking_dashboard", "current_status.json")
lock = threading.Lock()

state = {
    "spots": {},
    "last_updated": None,
    "total": 0,
    "occupied": 0,
    "available": 0,
}

predictions_state = {
    "predictions": {},
    "last_updated": None,
}


def load_state_from_disk():
    if os.path.exists(STATUS_FILE):
        try:
            with open(STATUS_FILE, "r") as f:
                saved = json.load(f)
                state.update(saved)
        except Exception:
            pass


def save_state_to_disk():
    with open(STATUS_FILE, "w") as f:
        json.dump(state, f, indent=2)


def recompute_counts():
    spots = state["spots"]
    total = len(spots)
    occupied = sum(1 for v in spots.values() if v == "occupied")
    state["total"] = total
    state["occupied"] = occupied
    state["available"] = total - occupied


@app.route("/")
def welcome():
    return send_from_directory(os.path.join(os.path.dirname(__file__), "parking_dashboard", "static"), "welcome.html")


@app.route("/dashboard")
def dashboard():
    return send_from_directory(os.path.dirname(__file__), "index.html")


@app.route("/api/status", methods=["GET"])
def get_status():
    with lock:
        return jsonify(state)


@app.route("/api/status", methods=["POST"])
def update_status():
    """Expects JSON body: {"spot_1": "empty", "spot_2": "occupied", ...}"""
    new_spots = request.get_json(force=True)
    if not isinstance(new_spots, dict):
        return jsonify({"error": "Body must be a JSON object of spot_id -> status"}), 400

    with lock:
        state["spots"] = new_spots
        state["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        recompute_counts()
        save_state_to_disk()

    return jsonify({"message": "Status updated", "state": state})


@app.route("/api/predict", methods=["GET"])
def get_predictions():
    with lock:
        return jsonify(predictions_state)


@app.route("/api/predict", methods=["POST"])
def update_predictions():
    """
    Expects JSON body like:
        {"spot_1": {"current": "empty", "predicted_in_15min": "occupied", "confidence": 0.8}, ...}
    (predict_availability.py --push_to_dashboard isko yahi bhejta hai)
    """
    new_predictions = request.get_json(force=True)
    if not isinstance(new_predictions, dict):
        return jsonify({"error": "Body must be a JSON object"}), 400

    with lock:
        predictions_state["predictions"] = new_predictions
        predictions_state["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return jsonify({"message": "Predictions updated"})


load_state_from_disk()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print("Starting Parking Dashboard server...")
    print(f"Welcome page: http://localhost:{port}")
    print(f"Dashboard:    http://localhost:{port}/dashboard")
    print(f"API:       http://localhost:{port}/api/status")
    print(f"Predict API: http://localhost:{port}/api/predict")
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)
