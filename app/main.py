from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from sqlalchemy import case, func, select, text
from sqlalchemy.orm import Session, joinedload

from app.config import settings
from app.db import Base, engine, get_db
from app.models import PredictionFeedback, PredictionLog
from app.predictor import ChurnPredictor
from app.schemas import (
    AnalyticsResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictionRecord,
    PredictionRequest,
    PredictionResponse,
    PredictionsListResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    Base.metadata.create_all(bind=engine)
    if getattr(app.state, "predictor", None) is None:
        model_path = Path(settings.MODEL_PATH)
        if model_path.is_file():
            app.state.predictor = ChurnPredictor(model_path=model_path)
        else:
            app.state.predictor = None
    yield


app = FastAPI(
    title="Customer Churn Prediction Service",
    version="1.0.0",
    lifespan=lifespan,
)


def get_predictor(request: Request) -> ChurnPredictor | None:
    return getattr(request.app.state, "predictor", None)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health(
    db: Session = Depends(get_db),
    predictor: ChurnPredictor | None = Depends(get_predictor),
) -> HealthResponse:
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    model_loaded = predictor is not None
    status = "ok" if (db_ok and model_loaded) else "degraded"
    return HealthResponse(
        status=status,
        model_loaded=model_loaded,
        model_name=predictor.best_model_name if predictor else None,
        model_version=predictor.model_version if predictor else None,
        db_ok=db_ok,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
def predict(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    predictor: ChurnPredictor | None = Depends(get_predictor),
) -> PredictionResponse:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    features = payload.model_dump(exclude={"customer_ref"})
    result = predictor.predict_one(features)

    log_entry = PredictionLog(
        customer_ref=payload.customer_ref,
        features_json=features,
        churn_probability=result["churn_probability"],
        predicted_churn=result["predicted_churn"],
        risk_level=result["risk_level"],
        model_version=result["model_version"],
        latency_ms=result["latency_ms"],
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    return PredictionResponse(
        prediction_id=log_entry.id,
        customer_ref=log_entry.customer_ref,
        **result,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
def predict_batch(
    payload: BatchPredictionRequest,
    db: Session = Depends(get_db),
    predictor: ChurnPredictor | None = Depends(get_predictor),
) -> BatchPredictionResponse:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    feature_rows = [item.model_dump(exclude={"customer_ref"}) for item in payload.items]
    results = predictor.predict_batch(feature_rows)

    logs = []
    for item, features, res in zip(payload.items, feature_rows, results):
        logs.append(
            PredictionLog(
                customer_ref=item.customer_ref,
                features_json=features,
                churn_probability=res["churn_probability"],
                predicted_churn=res["predicted_churn"],
                risk_level=res["risk_level"],
                model_version=res["model_version"],
                latency_ms=res["latency_ms"],
            )
        )

    db.add_all(logs)
    db.commit()
    for log_entry in logs:
        db.refresh(log_entry)

    predictions = [
        PredictionResponse(
            prediction_id=log_entry.id,
            customer_ref=log_entry.customer_ref,
            **res,
        )
        for log_entry, res in zip(logs, results)
    ]
    return BatchPredictionResponse(predictions=predictions, count=len(predictions))


@app.get("/predictions", response_model=PredictionsListResponse, tags=["Predictions"])
def list_predictions(
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    risk_level: Literal["low", "medium", "high"] | None = Query(default=None),
    db: Session = Depends(get_db),
) -> PredictionsListResponse:
    base_filter = []
    if risk_level is not None:
        base_filter.append(PredictionLog.risk_level == risk_level)

    total = db.scalar(select(func.count(PredictionLog.id)).where(*base_filter)) or 0
    rows = (
        db.scalars(
            select(PredictionLog)
            .options(joinedload(PredictionLog.feedback))
            .where(*base_filter)
            .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
            .offset(offset)
            .limit(limit)
        )
        .unique()
        .all()
    )

    items = [
        PredictionRecord(
            id=row.id,
            customer_ref=row.customer_ref,
            churn_probability=row.churn_probability,
            predicted_churn=row.predicted_churn,
            risk_level=row.risk_level,
            model_version=row.model_version,
            latency_ms=row.latency_ms,
            created_at=row.created_at,
            actual_churn=row.feedback.actual_churn if row.feedback else None,
        )
        for row in rows
    ]
    return PredictionsListResponse(items=items, total=total, limit=limit, offset=offset)


@app.post(
    "/predictions/{prediction_id}/feedback",
    response_model=FeedbackResponse,
    tags=["Feedback"],
)
def submit_feedback(
    prediction_id: int,
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
) -> FeedbackResponse:
    prediction = db.get(PredictionLog, prediction_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found.")

    existing = db.scalar(
        select(PredictionFeedback).where(PredictionFeedback.prediction_id == prediction_id)
    )
    if existing is not None:
        raise HTTPException(
            status_code=409,
            detail="Feedback for this prediction already exists.",
        )

    feedback = PredictionFeedback(
        prediction_id=prediction_id,
        actual_churn=payload.actual_churn,
        comment=payload.comment,
    )
    db.add(feedback)
    db.commit()
    db.refresh(feedback)
    return FeedbackResponse.model_validate(feedback)


@app.get("/analytics", response_model=AnalyticsResponse, tags=["Analytics"])
def analytics(db: Session = Depends(get_db)) -> AnalyticsResponse:
    agg = db.execute(
        select(
            func.count(PredictionLog.id),
            func.coalesce(func.avg(PredictionLog.churn_probability), 0.0),
            func.coalesce(func.avg(PredictionLog.latency_ms), 0.0),
            func.coalesce(
                func.sum(case((PredictionLog.predicted_churn.is_(True), 1), else_=0)),
                0,
            ),
        )
    ).one()

    total_predictions = int(agg[0] or 0)
    avg_probability = float(agg[1] or 0.0)
    avg_latency_ms = float(agg[2] or 0.0)
    predicted_churn_count = int(agg[3] or 0)
    predicted_churn_rate = (
        predicted_churn_count / total_predictions if total_predictions > 0 else 0.0
    )

    risk_distribution = {"low": 0, "medium": 0, "high": 0}
    risk_rows = db.execute(
        select(PredictionLog.risk_level, func.count(PredictionLog.id)).group_by(
            PredictionLog.risk_level
        )
    ).all()
    for level, count in risk_rows:
        risk_distribution[str(level)] = int(count)

    fb_agg = db.execute(
        select(
            func.count(PredictionFeedback.id),
            func.coalesce(
                func.sum(
                    case(
                        (PredictionFeedback.actual_churn == PredictionLog.predicted_churn, 1),
                        else_=0,
                    )
                ),
                0,
            ),
        ).join(PredictionLog, PredictionFeedback.prediction_id == PredictionLog.id)
    ).one()

    feedback_count = int(fb_agg[0] or 0)
    feedback_correct = int(fb_agg[1] or 0)
    feedback_accuracy = (
        round(feedback_correct / feedback_count, 4) if feedback_count > 0 else None
    )

    return AnalyticsResponse(
        total_predictions=total_predictions,
        predicted_churn_rate=round(predicted_churn_rate, 4),
        avg_probability=round(avg_probability, 4),
        avg_latency_ms=round(avg_latency_ms, 2),
        risk_distribution=risk_distribution,
        feedback_count=feedback_count,
        feedback_accuracy=feedback_accuracy,
    )
