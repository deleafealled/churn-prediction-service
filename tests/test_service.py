from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db import Base, get_db
from app.main import app


def _sample_customer(
    customer_ref: str = "cust-001",
    tenure: int = 2,
    contract: str = "Month-to-month",
    monthly_charges: float = 89.5,
    total_charges: float = 179.0,
) -> dict:
    return {
        "customer_ref": customer_ref,
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": contract,
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }


@pytest.fixture
def client(tmp_path):
    db_path = tmp_path / "test_churn.db"
    test_engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["db_ok"] is True
    assert data["model_name"] == "logistic_regression"
    assert data["model_version"] == "v1.0"


def test_predict_and_db_persistence(client):
    resp = client.post("/predict", json=_sample_customer("cust-101"))
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["prediction_id"], int)
    assert data["customer_ref"] == "cust-101"
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["risk_level"] in {"low", "medium", "high"}

    list_resp = client.get("/predictions")
    assert list_resp.status_code == 200
    listed = list_resp.json()
    assert listed["total"] == 1
    assert listed["items"][0]["id"] == data["prediction_id"]


def test_batch_predict_pagination_and_risk_filter(client):
    high_risk_customer = _sample_customer(
        customer_ref="cust-high",
        tenure=1,
        contract="Month-to-month",
        monthly_charges=99.0,
        total_charges=99.0,
    )
    low_risk_customer = _sample_customer(
        customer_ref="cust-low",
        tenure=60,
        contract="Two year",
        monthly_charges=25.0,
        total_charges=1500.0,
    )
    resp = client.post("/predict/batch", json={"items": [high_risk_customer, low_risk_customer]})
    assert resp.status_code == 200
    batch_data = resp.json()
    assert batch_data["count"] == 2
    assert len(batch_data["predictions"]) == 2

    page1 = client.get("/predictions", params={"limit": 1, "offset": 0}).json()
    page2 = client.get("/predictions", params={"limit": 1, "offset": 1}).json()
    assert page1["total"] == 2
    assert len(page1["items"]) == 1
    assert len(page2["items"]) == 1
    assert page1["items"][0]["id"] != page2["items"][0]["id"]

    risk = batch_data["predictions"][0]["risk_level"]
    filtered = client.get("/predictions", params={"risk_level": risk}).json()
    assert filtered["total"] >= 1
    assert all(item["risk_level"] == risk for item in filtered["items"])


def test_feedback_flow_and_analytics(client):
    pred = client.post("/predict", json=_sample_customer("cust-fb")).json()
    pred_id = pred["prediction_id"]

    fb_resp = client.post(
        f"/predictions/{pred_id}/feedback",
        json={"actual_churn": pred["predicted_churn"], "comment": "verified"},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["prediction_id"] == pred_id

    dup_resp = client.post(
        f"/predictions/{pred_id}/feedback",
        json={"actual_churn": False},
    )
    assert dup_resp.status_code == 409

    not_found = client.post(
        "/predictions/999999/feedback",
        json={"actual_churn": True},
    )
    assert not_found.status_code == 404

    analytics_resp = client.get("/analytics")
    assert analytics_resp.status_code == 200
    analytics = analytics_resp.json()
    assert analytics["total_predictions"] == 1
    assert analytics["feedback_count"] == 1
    assert analytics["feedback_accuracy"] == 1.0
    assert sum(analytics["risk_distribution"].values()) == 1


def test_predict_validation_error_returns_422(client):
    bad_payload = _sample_customer()
    bad_payload["tenure"] = -5
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422
