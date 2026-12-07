"""API contract tests. Training artifacts must exist before these tests run."""
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

VALID_LOW = {
    "requests_per_second": 500, "cpu_utilization": 45,
    "pending_requests": 100, "upstream_latency": 150,
    "retry_rate": 5, "active_instances": 10,
    "cache_hit_rate": 80, "promotion_active": 0,
}
VALID_HIGH = {
    "requests_per_second": 1800, "cpu_utilization": 95,
    "pending_requests": 1400, "upstream_latency": 850,
    "retry_rate": 30, "active_instances": 3,
    "cache_hit_rate": 20, "promotion_active": 1,
}

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_valid_prediction_one():
    response = client.post("/predict", json=VALID_LOW)
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)
    assert response.json()["result"] in ("SLA Breach Risk", "Service Stable")

def test_valid_prediction_two():
    response = client.post("/predict", json=VALID_HIGH)
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)

def test_invalid_negative_request_rate():
    bad = {**VALID_LOW, "requests_per_second": -1}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422

def test_invalid_cpu_above_range():
    bad = {**VALID_LOW, "cpu_utilization": 101}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422

def test_invalid_cpu_below_range():
    bad = {**VALID_LOW, "cpu_utilization": 9.9}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
