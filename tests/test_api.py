from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from API import server
from common.schema import FEATURE_COLUMNS

PATIENT = {
    "age": 55,
    "sex": 1,
    "cp": 0,
    "trestbps": 160,
    "chol": 289,
    "fbs": 0,
    "restecg": 0,
    "thalach": 145,
    "exang": 1,
    "oldpeak": 0.8,
    "slope": 1,
    "ca": 1,
    "thal": 3,
}


@pytest.fixture
def model():
    model = Mock()
    model.predict.return_value = [1]
    return model


@pytest.fixture
def client(monkeypatch, model):
    monkeypatch.setattr(server, "load_model", lambda: model)
    with TestClient(server.app) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"healthy": "true"}


def test_webpage(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'id="train-button"' in response.text
    assert 'id="predict-button"' in response.text


def test_predict(client, model):
    response = client.post("/predict", json=PATIENT)
    assert response.status_code == 200
    assert response.json() == {"prediction": 1}
    features = model.predict.call_args.args[0]
    assert list(features.columns) == FEATURE_COLUMNS
    assert features.iloc[0].to_dict() == PATIENT


@pytest.mark.parametrize(
    "changes", [{"sex": 3}, {"age": -1}, {"unknown": 1}, {"oldpeak": "NaN"}]
)
def test_invalid_input(client, changes):
    assert client.post("/predict", json=PATIENT | changes).status_code == 422


def test_missing_feature(client):
    patient = {key: value for key, value in PATIENT.items() if key != "age"}
    assert client.post("/predict", json=patient).status_code == 422


def test_prediction_error(client, model):
    model.predict.side_effect = ValueError("private internal details")
    response = client.post("/predict", json=PATIENT)
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}


def test_not_ready():
    client = TestClient(server.app)
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=PATIENT).status_code == 503


def test_training_reloads_model(client, monkeypatch, model):
    training = Mock()
    new_model = Mock()
    new_model.predict.return_value = [0]
    monkeypatch.setattr(server, "run_training", training)
    monkeypatch.setattr(server, "load_model", lambda: new_model)

    assert client.get("/train/status").json() == {"status": "idle"}
    response = client.post("/train")
    assert response.status_code == 202
    assert response.json() == {"status": "running"}
    training.assert_called_once()
    assert client.get("/train/status").json() == {"status": "completed"}
    assert client.post("/predict", json=PATIENT).json() == {"prediction": 0}
    model.predict.assert_not_called()


def test_training_error_keeps_model(client, monkeypatch, model):
    monkeypatch.setattr(server, "run_training", Mock(side_effect=RuntimeError("test")))
    assert client.post("/train").status_code == 202
    assert client.get("/train/status").json() == {"status": "failed"}
    assert client.post("/predict", json=PATIENT).json() == {"prediction": 1}


def test_prevent_duplicate_training(client, monkeypatch):
    training = Mock()
    monkeypatch.setattr(server, "run_training", training)
    with server.app.state.training_lock:
        server.app.state.training_status = "running"
    assert client.post("/train").status_code == 409
    training.assert_not_called()


def test_reload_error_keeps_old_model(client, monkeypatch):
    monkeypatch.setattr(server, "run_training", Mock())
    monkeypatch.setattr(server, "load_model", Mock(side_effect=RuntimeError("test")))
    assert client.post("/train").status_code == 202
    assert client.get("/train/status").json() == {"status": "failed"}
    assert client.post("/predict", json=PATIENT).json() == {"prediction": 1}
