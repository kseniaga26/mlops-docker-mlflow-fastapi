from pathlib import Path

import pytest

from common.schema import MODEL_ALIAS
from scripts.register_model import promote_model, register_candidate
from scripts.train import load_data, train_model

ROOT = Path(__file__).resolve().parents[1]


def test_register_roundtrip(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    db = (tmp_path / "tracking.db").as_posix()
    previous_uri = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri(f"sqlite:///{db}")
        mlflow.create_experiment(
            "registry-test", artifact_location=(tmp_path / "artifacts").as_uri()
        )
        mlflow.set_experiment("registry-test")
        x_train, x_test, y_train, y_test = load_data(ROOT / "data/heart.csv")
        config = {
            "model_name": "DecisionTreeClassifier",
            "preproc_strategy": "tree",
            "hyperparameters": {"max_depth": 2},
        }
        _, _, uri, _ = train_model(
            "candidate", config, x_train, y_train, x_test, y_test
        )
        name = "test_model"
        first = register_candidate(uri, name, tags={"algorithm": "DecisionTree"})
        promote_model(name, first, x_test.head(2))
        second = register_candidate(uri, name, tags={"algorithm": "DecisionTree"})
        promote_model(name, second, x_test.head(2))
        assert first == "1"
        assert second == "2"
        client = mlflow.MlflowClient()
        assert str(client.get_model_version_by_alias(name, MODEL_ALIAS).version) == "2"
        versions = client.search_model_versions(f"name = '{name}'")
        assert {str(version.version) for version in versions} == {"1", "2"}
        previous = mlflow.pyfunc.load_model(f"models:/{name}/{first}")
        assert len(previous.predict(x_test.head(2))) == 2
    finally:
        mlflow.set_tracking_uri(previous_uri)
