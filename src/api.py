"""Minimal stdlib JSON API around the saved pipeline (no extra deps).

POST /predict with a JSON object of the 10 feature fields returns
{"default_probability": float, "risk_band": "Low|Medium|High"}.
Educational only, not for real lending decisions.
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import clean_data
from src.synthetic import FEATURES

ROOT = Path(__file__).resolve().parents[1]
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(ROOT / "models" / "loan_default_model.joblib")
    return _model


def predict_payload(payload: dict, model=None) -> dict:
    missing = [f for f in FEATURES if f not in payload]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    row = pd.DataFrame([{f: float(payload[f]) for f in FEATURES}])
    prob = float((model or get_model()).predict_proba(clean_data(row))[0, 1])
    band = "Low" if prob < 0.05 else "Medium" if prob < 0.15 else "High"
    return {"default_probability": round(prob, 4), "risk_band": band}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/predict":
            return self._send(404, {"error": "use POST /predict"})
        try:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._send(200, predict_payload(payload))
        except (ValueError, KeyError, TypeError) as e:
            self._send(400, {"error": str(e)})

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
