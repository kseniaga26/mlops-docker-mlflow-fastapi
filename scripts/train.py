import logging
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from common.schema import (
    CATEGORICAL_COLS,
    DEFAULT_TRACKING_URI,
    FEATURE_COLUMNS,
    MODEL_NAME,
    NUMERICAL_COLS,
)
from scripts.constant import get_estimator
from scripts.register_model import promote_model, register_candidate

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42


def load_data(
    path: Path | str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = pd.read_csv(path).drop_duplicates()
    required = FEATURE_COLUMNS + ["target"]
    if set(df.columns) != set(required):
        raise ValueError("Dataset columns do not match the feature schema")
    if df[required].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if set(df["target"]) != {0, 1}:
        raise ValueError("Expected binary target with both classes")
    return train_test_split(
        df[FEATURE_COLUMNS],
        df["target"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["target"],
    )


def build_preprocessor(strategy: str) -> ColumnTransformer:
    encoder: OrdinalEncoder | OneHotEncoder
    scaler: str | StandardScaler
    if strategy == "tree":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        scaler = "passthrough"
    elif strategy == "linear":
        encoder = OneHotEncoder(handle_unknown="ignore")
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unknown preprocessing strategy: {strategy}")

    return ColumnTransformer(
        [
            ("num", scaler, NUMERICAL_COLS),
            ("cat", encoder, CATEGORICAL_COLS),
        ]
    )


def build_pipeline(model_cfg: dict[str, Any]) -> Pipeline:
    estimator = get_estimator(model_cfg["model_name"])
    params = dict(model_cfg.get("hyperparameters", {}))
    if "random_state" in estimator().get_params():
        params.setdefault("random_state", RANDOM_STATE)
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(model_cfg["preproc_strategy"])),
            ("model", estimator(**params)),
        ]
    )


def evaluate(
    pipeline: Pipeline, features: pd.DataFrame, labels: pd.Series
) -> dict[str, float]:
    predictions = pipeline.predict(features)
    scores = (
        pipeline.predict_proba(features)[:, 1]
        if hasattr(pipeline, "predict_proba")
        else pipeline.decision_function(features)
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def train_model(
    run_name: str,
    model_cfg: dict[str, Any],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[Pipeline, float, str, str]:
    import mlflow
    import mlflow.sklearn

    pipeline = build_pipeline(model_cfg)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(pipeline.named_steps["model"].get_params())
        pipeline.fit(x_train, y_train)
        metrics = evaluate(pipeline, x_valid, y_valid)
        mlflow.log_metrics(metrics)
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            input_example=x_train.head(5),
        )
        return pipeline, metrics["f1"], model_info.model_uri, run.info.run_id


def main() -> None:
    import mlflow

    logging.basicConfig(level=logging.INFO)
    config_path = Path(
        os.getenv("TRAIN_CONFIG_PATH", str(ROOT / "scripts/config.yaml"))
    )
    data_path = Path(os.getenv("TRAIN_DATA_PATH", str(ROOT / "data/heart.csv")))
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    x_train, x_test, y_train, y_test = load_data(data_path)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train,
        y_train,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(config["name_experiment"])

    model_name = os.getenv("MLFLOW_MODEL_NAME", MODEL_NAME)
    batch_id = uuid4().hex
    results = []
    for run_name, model_cfg in config["model"].items():
        logger.info("Training %s", run_name)
        pipeline, score, model_uri, run_id = train_model(
            run_name, model_cfg, x_train, y_train, x_valid, y_valid
        )
        version = register_candidate(
            model_uri,
            model_name,
            tags={
                "algorithm": model_cfg["model_name"],
                "candidate": run_name,
                "training_batch": batch_id,
                "validation_f1": str(score),
            },
        )
        results.append((pipeline, score, version, run_id))
    if not results:
        raise ValueError("No models configured")

    winner, score, version, run_id = max(results, key=lambda result: result[1])
    test_metrics = evaluate(winner, x_test, y_test)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(
            {f"test_{name}": value for name, value in test_metrics.items()}
        )
    logger.info("Best validation F1: %.4f; test metrics: %s", score, test_metrics)
    promote_model(model_name, version, x_test.head(2))


if __name__ == "__main__":
    main()
