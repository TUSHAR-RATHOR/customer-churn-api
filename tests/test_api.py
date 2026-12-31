from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_valid_customer():
    payload = {
        "tenure": 2,
        "MonthlyCharges": 85.0,
        "TotalCharges": 170.0,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["churn_prediction"] in (0, 1)
    assert data["churn_label"] in ("Yes", "No")
    assert 0.0 <= data["churn_probability"] <= 1.0


def test_predict_rejects_negative_tenure():
    payload = {
        "tenure": -5,
        "MonthlyCharges": 85.0,
        "TotalCharges": 170.0,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422