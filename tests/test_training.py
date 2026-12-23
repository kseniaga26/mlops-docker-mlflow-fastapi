from pathlib import Path

import pandas as pd
import pytest
import yaml

from common.schema import FEATURE_COLUMNS
from scripts.train import build_pipeline, build_preprocessor, evaluate, load_data

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "scripts/config.yaml").read_text(encoding="utf-8"))


def test_load_data():
    x_train, x_test, y_train, y_test = load_data(ROOT / "data/heart.csv")
    assert len(x_train) + len(x_test) == 302
    assert list(x_train.columns) == FEATURE_COLUMNS
    assert set(y_train) == set(y_test) == {0, 1}
    assert not x_train.merge(x_test, on=FEATURE_COLUMNS).shape[0]


@pytest.mark.parametrize("name", list(CONFIG["model"]))
def test_configured_pipeline(name):
    config = CONFIG["model"][name]
    if config["model_name"] == "XGBClassifier":
        pytest.importorskip("xgboost")
    x_train, x_test, y_train, y_test = load_data(ROOT / "data/heart.csv")
    model = build_pipeline(config)
    model.fit(x_train, y_train)
    metrics = evaluate(model, x_test, y_test)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= score <= 1 for score in metrics.values())
    unknown = pd.DataFrame([x_test.iloc[0].to_dict()], columns=FEATURE_COLUMNS)
    unknown["thal"] = 99
    assert model.predict(unknown)[0] in (0, 1)


def test_invalid_model():
    with pytest.raises(ValueError, match="Unknown model"):
        build_pipeline({"model_name": "not_a_model"})


def test_invalid_strategy():
    with pytest.raises(ValueError, match="Unknown preprocessing strategy"):
        build_preprocessor("not_a_strategy")


def test_invalid_data(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"target": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Dataset columns"):
        load_data(path)
