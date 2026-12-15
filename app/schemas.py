from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    customer_ref: str | None = Field(default=None, max_length=128)
    gender: str
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(..., ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(..., ge=0.0)
    TotalCharges: float = Field(..., ge=0.0)


class BatchPredictionRequest(BaseModel):
    items: list[PredictionRequest] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    prediction_id: int
    customer_ref: str | None = None
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_churn: bool
    risk_level: Literal["low", "medium", "high"]
    model_name: str
    model_version: str
    latency_ms: float = Field(..., ge=0.0)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class PredictionRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    customer_ref: str | None
    churn_probability: float
    predicted_churn: bool
    risk_level: str
    model_version: str
    latency_ms: float
    created_at: datetime
    actual_churn: bool | None = None


class PredictionsListResponse(BaseModel):
    items: list[PredictionRecord]
    total: int
    limit: int
    offset: int


class FeedbackRequest(BaseModel):
    actual_churn: bool
    comment: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prediction_id: int
    actual_churn: bool
    comment: str | None
    created_at: datetime


class AnalyticsResponse(BaseModel):
    total_predictions: int
    predicted_churn_rate: float
    avg_probability: float
    avg_latency_ms: float
    risk_distribution: dict[str, int]
    feedback_count: int
    feedback_accuracy: float | None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    db_ok: bool
