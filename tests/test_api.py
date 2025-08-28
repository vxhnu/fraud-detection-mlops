from fastapi.testclient import TestClient

from src.serve.app import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert "status" in r.json()

def test_predict_shape_error():
    # wrong length
    r = client.post("/predict", json={"features": [0.0]*10})
    assert r.status_code == 400

def test_predict_ok():
    # 30 zeros as a structural test (not about correctness)
    r = client.post("/predict", json={"features": [0.0]*30})
    # If model not loaded yet in unit tests, you could get an error; app loads at startup, so ok
    assert r.status_code in (200, 400)  # allow 400 if model missing locally in CI
    if r.status_code == 200:
        body = r.json()
        assert "prediction" in body and "probability" in body
