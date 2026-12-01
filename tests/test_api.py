from fastapi.testclient import TestClient

from mlservice.app import create_app


def client(trained_dir):
    return TestClient(create_app(models_dir=trained_dir))


def test_health_reports_loaded_model(trained_dir):
    r = client(trained_dir).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["version"] == "test-20260101-000000"


def test_model_info_exposes_metadata(trained_dir):
    body = client(trained_dir).get("/model").json()
    assert body["model_name"] == "synthetic"
    assert len(body["feature_names"]) == 4


def test_predict_endpoint(trained_dir):
    r = client(trained_dir).post("/predict", json={"features": [0.2, 0.2, 0.2, 0.2]})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in (0, 1)
    assert 0 <= body["probability"] <= 1


def test_predict_rejects_wrong_length(trained_dir):
    r = client(trained_dir).post("/predict", json={"features": [0.1, 0.2]})
    assert r.status_code == 422


def test_predict_batch(trained_dir):
    r = client(trained_dir).post(
        "/predict/batch", json={"instances": [[0.1] * 4, [0.9] * 4]}
    )
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2


def test_predict_batch_rejects_empty(trained_dir):
    r = client(trained_dir).post("/predict/batch", json={"instances": []})
    assert r.status_code == 422
