from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def classify_risk(probability: float) -> str:
    if probability < 0.35:
        return "low"
    if probability < 0.65:
        return "medium"
    return "high"


class ChurnPredictor:
    def __init__(self, model_path: str | Path = "artifacts/best_model.joblib") -> None:
        self.model_path = Path(model_path)
        artifact = joblib.load(self.model_path)
        self.pipeline = artifact["pipeline"]
        self.feature_columns: list[str] = list(
            artifact.get("feature_columns", FEATURE_COLUMNS)
        )
        self.best_model_name = str(artifact.get("best_model_name", "unknown"))
        self.model_version = str(artifact.get("model_version", "v1.0"))
        self.threshold = float(artifact.get("threshold", 0.5))

    def predict_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        df = pd.DataFrame(items)[self.feature_columns]
        probs = self.pipeline.predict_proba(df)[:, 1]
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(total_ms / max(len(items), 1), 2)

        results: list[dict[str, Any]] = []
        for prob_val in probs:
            prob = float(prob_val)
            results.append(
                {
                    "churn_probability": round(prob, 6),
                    "predicted_churn": prob >= self.threshold,
                    "risk_level": classify_risk(prob),
                    "model_name": self.best_model_name,
                    "model_version": self.model_version,
                    "latency_ms": per_item_ms,
                }
            )
        return results

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        return self.predict_batch([features])[0]
