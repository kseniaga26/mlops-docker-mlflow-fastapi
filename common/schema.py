from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
NUMERICAL_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLS = [
    column for column in FEATURE_COLUMNS if column not in NUMERICAL_COLS
]

MODEL_NAME = "heart_disease_prediction"
MODEL_ALIAS = "champion"
DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"

PositiveInt = Annotated[int, Field(gt=0)]


class InputPatient(BaseModel):
    """Input format of the educational dataset, not a medical assessment."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    age: PositiveInt
    sex: Literal[0, 1]
    cp: Literal[0, 1, 2, 3]
    trestbps: PositiveInt
    chol: PositiveInt
    fbs: Literal[0, 1]
    restecg: Literal[0, 1, 2]
    thalach: PositiveInt
    exang: Literal[0, 1]
    oldpeak: float
    slope: Literal[0, 1, 2]
    ca: Literal[0, 1, 2, 3, 4]
    thal: Literal[0, 1, 2, 3]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()], columns=FEATURE_COLUMNS)
