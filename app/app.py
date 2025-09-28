"""from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware  # ← add this
from pydantic import BaseModel
import numpy as np
import joblib
import os
from typing import Dict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

MODEL_PATH = os.environ.get("MODEL_PATH", "xgb_model.pkl")
ENCODER_PATH = os.environ.get("ENCODER_PATH", "encoder.pkl")
SCALER_PATH = os.environ.get("SCALER_PATH", "scaler.pkl")
XTEST_PATH = os.environ.get("XTEST_PATH", "X_test.pkl")
YTEST_PATH = os.environ.get("YTEST_PATH", "y_test.pkl")

def load_artifacts():
    artifacts = {}
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    artifacts["model"] = joblib.load(MODEL_PATH)
    artifacts["label_encoder"] = joblib.load(ENCODER_PATH) if os.path.exists(ENCODER_PATH) else None
    artifacts["scaler"] = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    return artifacts

artifacts = load_artifacts()
model = artifacts["model"]
encoder = artifacts["encoder"]
#scaler = artifacts.get("scaler", None)

# ------------------ NEW: CORS ------------------
app = FastAPI(title="Exoplanet Predictor API", version="1.0")

# During dev, list the origins you actually use to serve index.html
# e.g. python -m http.server 8080 → http://localhost:8080
# If opening with file://, browser Origin is "null".
ALLOWED_ORIGINS = [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:3002",       # ← VS Code Live Preview
    "http://127.0.0.1:3002",
    "http://127.0.0.1:3000",       # ← VS Code Live Preview
    "null",                        # only if opening file:// during dev
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,   # or ["*"] while debugging
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# -----------------------------------------------

class InputData(BaseModel):
    features: list

@app.get("/")
def root():
    return {"status": "ok", "message": "Model server running"}

@app.post("/predict")
def predict(data: InputData) -> Dict:
    if not isinstance(data.features, list):
        raise HTTPException(status_code=400, detail="features must be a list")

    # ---- NEW: sanity check length if model exposes it ----
    expected = getattr(model, "n_features_in_", None)
    if expected is not None and len(data.features) != int(expected):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected} features, got {len(data.features)}"
        )
    # ------------------------------------------------------

    X_input = np.array(data.features, dtype=float).reshape(1, -1)
    if scaler is not None:
        X_input = scaler.transform(X_input)

    try:
        proba = model.predict_proba(X_input)
        y_idx = int(np.argmax(proba, axis=1)[0])
        confidence = float(np.max(proba))
    except AttributeError:
        y_pred = model.predict(X_input)
        y_idx = int(y_pred[0])
        confidence = 1.0

    if label_encoder is not None:
        try:
            pred_label = label_encoder.inverse_transform([y_idx])[0]
        except Exception:
            pred_label = str(y_idx)
    else:
        pred_label = str(y_idx)

    return {
        "prediction": pred_label,
        "prediction_index": y_idx,
        "confidence": confidence
    }

@app.get("/model-info")
def info():
    return {
        "model_path": MODEL_PATH,
        "has_label_encoder": label_encoder is not None,
        "has_scaler": scaler is not None,
        "n_features_in": getattr(model, "n_features_in_", None),
    }"""
# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import os
from typing import Dict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

MODEL_PATH = os.environ.get("MODEL_PATH", "xgb_model.pkl")
ENCODER_PATH = os.environ.get("ENCODER_PATH", "label_encoder.pkl")
SCALER_PATH = os.environ.get("SCALER_PATH", "scaler.pkl")
XTEST_PATH = os.environ.get("XTEST_PATH", "X_test.pkl")
YTEST_PATH = os.environ.get("YTEST_PATH", "y_test.pkl")

def load_artifacts():
    artifacts = {}
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    artifacts["model"] = joblib.load(MODEL_PATH)
    artifacts["label_encoder"] = joblib.load(ENCODER_PATH) if os.path.exists(ENCODER_PATH) else None
    artifacts["scaler"] = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    metrics = {}
    if os.path.exists(XTEST_PATH) and os.path.exists(YTEST_PATH):
        X_test = joblib.load(XTEST_PATH)
        y_test = joblib.load(YTEST_PATH)
        try:
            y_test_pred = artifacts["model"].predict(X_test)
            metrics = {
                "accuracy": float(accuracy_score(y_test, y_test_pred)),
                "precision": float(precision_score(y_test, y_test_pred, average="weighted")),
                "recall": float(recall_score(y_test, y_test_pred, average="weighted")),
                "f1_score": float(f1_score(y_test, y_test_pred, average="weighted"))
            }
        except Exception:
            metrics = {}
    artifacts["metrics"] = metrics
    return artifacts

artifacts = load_artifacts()
model = artifacts["model"]
label_encoder = artifacts["label_encoder"]
scaler = artifacts.get("scaler", None)
fixed_metrics = artifacts.get("metrics", {})

app = FastAPI(title="Exoplanet Predictor API", version="1.0")

class InputData(BaseModel):
    features: list

@app.get("/")
def root():
    return {"status": "ok", "message": "Model server running"}

@app.post("/predict")
def predict(data: InputData) -> Dict:
    if not isinstance(data.features, list):
        raise HTTPException(status_code=400, detail="features must be a list")
    X_input = np.array(data.features, dtype=float).reshape(1, -1)
    if scaler is not None:
        X_input = scaler.transform(X_input)
    try:
        proba = model.predict_proba(X_input)
        y_idx = int(np.argmax(proba, axis=1)[0])
        confidence = float(np.max(proba))
    except AttributeError:
        y_pred = model.predict(X_input)
        y_idx = int(y_pred[0])
        confidence = 1.0
    if label_encoder is not None:
        pred_label = label_encoder.inverse_transform([y_idx])[0]
    else:
        pred_label = str(y_idx)
    result = {
        "prediction": pred_label,
        "prediction_index": y_idx,
        "confidence": confidence,
        "metrics": fixed_metrics
    }
    return result

@app.get("/model-info")
def info():
    return {
        "model_path": MODEL_PATH,
        "has_label_encoder": label_encoder is not None,
        "has_scaler": scaler is not None,
        "metrics": fixed_metrics
    }
