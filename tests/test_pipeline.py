import importlib
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
constant = importlib.import_module("constant")
register_model = importlib.import_module("register_model")
train = importlib.import_module("train")


def test_dataset_and_model_config_contract() -> None:
    data = pd.read_csv(ROOT / "data" / "heart.csv")
    features = set(constant.NUMERICAL_COLS) | set(constant.CATEGORICAL_COLS)
    config = yaml.safe_load((ROOT / "scripts" / "config.yaml").read_text())

    assert set(data.columns) == features | {"target"}
    assert len(data) == 1025
    assert not data.isna().any().any()
    assert data["target"].value_counts().to_dict() == {1: 526, 0: 499}
    assert data.duplicated().sum() == 723
    assert set(constant.NUMERICAL_COLS).isdisjoint(constant.CATEGORICAL_COLS)
    assert len(config["model"]) == 8
    for model in config["model"].values():
        constant.MODEL_REGISTRY[model["model_name"]](**model["hyperparameters"])
        assert model["preproc_strategy"] in {"linear", "tree"}


def test_preprocessors_handle_unknown_categories() -> None:
    tree = train.build_preprocessor("tree")
    linear = train.build_preprocessor("linear")
    tree_encoder = tree.transformers[1][1]
    linear_encoder = linear.transformers[1][1]

    assert isinstance(tree_encoder, OrdinalEncoder)
    assert tree_encoder.unknown_value == -1
    assert isinstance(linear.transformers[0][1], StandardScaler)
    assert isinstance(linear_encoder, OneHotEncoder)
    assert linear_encoder.handle_unknown == "ignore"


def test_load_data_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    pd.DataFrame({"feature": range(10), "target": [0, 1] * 5}).to_csv(path, index=False)

    split = train.load_data(path)

    assert [len(part) for part in split] == [8, 2, 8, 2]
    assert "target" not in split[0].columns


def test_train_model_logs_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    data = pd.read_csv(ROOT / "data" / "heart.csv").head(40)
    x, y = data.drop(columns="target"), data["target"]
    log_metric, log_model = Mock(), Mock(return_value="artifact")
    monkeypatch.setattr(train.mlflow, "active_run", Mock(return_value=None))
    monkeypatch.setattr(train.mlflow, "start_run", Mock(return_value=nullcontext()))
    monkeypatch.setattr(train.mlflow, "log_metric", log_metric)
    monkeypatch.setattr(train.mlflow, "log_params", Mock())
    monkeypatch.setitem(
        train.mlflow.__dict__, "sklearn", SimpleNamespace(log_model=log_model)
    )

    result = train.train_model(
        "test",
        {
            "model_name": "DecisionTreeClassifier",
            "preproc_strategy": "tree",
            "hyperparameters": {"max_depth": 2, "random_state": 42},
        },
        x.iloc[:30],
        y.iloc[:30],
        x.iloc[30:],
        y.iloc[30:],
    )

    assert result == "artifact"
    assert {call.args[0] for call in log_metric.call_args_list} == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    }


def test_register_best_model(monkeypatch: pytest.MonkeyPatch) -> None:
    register = Mock()
    monkeypatch.setattr(register_model.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(
        register_model.mlflow,
        "search_runs",
        Mock(return_value=pd.DataFrame([{"run_id": "best-run"}])),
    )
    monkeypatch.setattr(
        register_model.mlflow, "start_run", Mock(return_value=nullcontext())
    )
    monkeypatch.setattr(register_model.mlflow, "register_model", register)

    register_model.register_best_model("heart_disease_prediction")

    register.assert_called_once_with(
        model_uri="runs:/best-run/model", name="heart_disease_prediction"
    )


def test_register_best_model_requires_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(register_model.mlflow, "set_tracking_uri", Mock())
    monkeypatch.setattr(
        register_model.mlflow, "search_runs", Mock(return_value=pd.DataFrame())
    )

    with pytest.raises(RuntimeError, match="No completed MLflow runs"):
        register_model.register_best_model("heart_disease_prediction")
