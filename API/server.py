import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Protocol

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from API.training import run_training
from common.schema import DEFAULT_TRACKING_URI, MODEL_ALIAS, MODEL_NAME, InputPatient

logger = logging.getLogger(__name__)


class PredictionModel(Protocol):
    def predict(self, data: pd.DataFrame): ...


class PredictionResponse(BaseModel):
    prediction: int


def load_model() -> PredictionModel:
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    model_uri = os.getenv("MLFLOW_MODEL_URI", f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    model = mlflow.pyfunc.load_model(model_uri)
    logger.info("Model loaded: %s", model_uri)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = load_model()
    app.state.training_lock = Lock()
    app.state.training_status = "idle"
    try:
        yield
    finally:
        del app.state.model


app = FastAPI(title="Heart Disease ML Demo", lifespan=lifespan)


@app.get("/health")
def health_check(request: Request) -> dict[str, str]:
    if getattr(request.app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"healthy": "true"}


@app.get("/", include_in_schema=False)
def webpage() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"), media_type="text/html")


def train_and_reload() -> None:
    try:
        run_training()
        new_model = load_model()
        with app.state.training_lock:
            app.state.model = new_model
            app.state.training_status = "completed"
    except Exception:
        logger.exception("Training or model reload failed")
        with app.state.training_lock:
            app.state.training_status = "failed"


@app.post("/train", status_code=202)
def start_training(background_tasks: BackgroundTasks) -> dict[str, str]:
    with app.state.training_lock:
        if app.state.training_status == "running":
            raise HTTPException(status_code=409, detail="Training is already running")
        app.state.training_status = "running"
    background_tasks.add_task(train_and_reload)
    return {"status": "running"}


@app.get("/train/status")
def training_status() -> dict[str, str]:
    with app.state.training_lock:
        return {"status": app.state.training_status}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: InputPatient, request: Request) -> PredictionResponse:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    try:
        prediction = int(model.predict(data.to_frame())[0])
        if prediction not in (0, 1):
            raise ValueError("Invalid model output")
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
    return PredictionResponse(prediction=prediction)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
