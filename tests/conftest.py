from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from API import server


class DummyModel:
    last_features: pd.DataFrame | None = None

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        self.last_features = features.copy()
        return np.array([1])


@pytest.fixture
def dummy_model() -> DummyModel:
    return DummyModel()


@pytest.fixture
def client(
    dummy_model: DummyModel,
) -> Iterator[TestClient]:
    server.app.state.model = dummy_model
    test_client = TestClient(server.app)
    try:
        yield test_client
    finally:
        test_client.close()
        del server.app.state.model
