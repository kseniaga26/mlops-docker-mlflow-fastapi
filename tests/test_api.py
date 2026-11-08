import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from API import server

VALID_PATIENT = (
    pd.read_csv(Path(__file__).parents[1] / "data" / "heart.csv", nrows=1)
    .drop(columns="target")
    .iloc[0]
    .to_dict()
)
INVALID_PATIENTS = [
    {key: value for key, value in VALID_PATIENT.items() if key != "age"},
    VALID_PATIENT | {"age": "not-an-integer"},
]


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"healthy": "true"}


def test_welcome(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "FastAPI server is up."}


def test_predict_returns_integer_and_preserves_feature_order(
    client: TestClient, dummy_model
) -> None:
    response = client.post("/predict", json=VALID_PATIENT)

    assert response.status_code == 200
    assert response.json() == {"prediction": 1}
    assert dummy_model.last_features is not None
    pd.testing.assert_frame_equal(
        dummy_model.last_features,
        pd.DataFrame([VALID_PATIENT]),
        check_dtype=False,
    )


@pytest.mark.parametrize("payload", INVALID_PATIENTS)
def test_predict_rejects_invalid_payloads(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_lifespan_loads_and_releases_model(monkeypatch: pytest.MonkeyPatch) -> None:
    model = object()
    load_model = Mock(return_value=model)
    set_tracking_uri = Mock()
    monkeypatch.setitem(
        server.mlflow.__dict__,
        "pyfunc",
        SimpleNamespace(load_model=load_model),
    )
    monkeypatch.setattr(server.mlflow, "set_tracking_uri", set_tracking_uri)

    async def exercise_lifespan() -> None:
        async with server.lifespan(server.app):
            assert server.app.state.model is model

    asyncio.run(exercise_lifespan())

    assert not hasattr(server.app.state, "model")
    set_tracking_uri.assert_called_once_with(server.mlflow_uri)
    load_model.assert_called_once_with(server.model_uri)
