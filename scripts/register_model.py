import logging

import pandas as pd

from common.schema import MODEL_ALIAS

logger = logging.getLogger(__name__)


def register_candidate(
    model_uri: str, model_name: str, tags: dict[str, str] | None = None
) -> str:
    """Append a model version without removing previously registered versions."""
    import mlflow

    version = mlflow.register_model(model_uri=model_uri, name=model_name, tags=tags)
    logger.info("Registered %s / version %s", model_name, version.version)
    return str(version.version)


def promote_model(model_name: str, version: str, sample: pd.DataFrame) -> str:
    """Verify an existing version and move the serving alias to it."""
    import mlflow
    from mlflow import MlflowClient

    registered_uri = f"models:/{model_name}/{version}"
    loaded_model = mlflow.pyfunc.load_model(registered_uri)
    predictions = loaded_model.predict(sample)
    if len(predictions) != len(sample) or not set(predictions).issubset({0, 1}):
        raise RuntimeError("Registered model failed the prediction smoke test")

    MlflowClient().set_registered_model_alias(model_name, MODEL_ALIAS, version)
    logger.info("Promoted %s to alias %s", registered_uri, MODEL_ALIAS)
    return registered_uri
