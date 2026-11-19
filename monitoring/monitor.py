import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

import mlflow
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import GroupBy, MeanValue
from evidently.presets import DataDriftPreset
from prometheus_client import Counter, Gauge, start_http_server
from sklearn.metrics import f1_score

LOGGER = logging.getLogger(__name__)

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
MONITORED_COLUMNS = [*FEATURE_COLUMNS, "target", "prediction"]

MODEL_F1 = Gauge(
    "ml_model_f1_score",
    "F1 score of the registered model on the current labelled batch.",
)
DRIFTED_COLUMNS_SHARE = Gauge(
    "ml_drifted_columns_share",
    "Share of monitored columns in which Evidently detected drift.",
)
DEMOGRAPHIC_PARITY_DIFFERENCE = Gauge(
    "ml_demographic_parity_difference",
    "Absolute difference between the highest and lowest prediction rates by sex.",
)
ERROR_RATE_DIFFERENCE = Gauge(
    "ml_error_rate_difference",
    "Absolute difference between the highest and lowest error rates by sex.",
)
GROUP_SELECTION_RATE = Gauge(
    "ml_group_selection_rate",
    "Positive prediction rate calculated by Evidently for a sensitive group.",
    ["sex"],
)
GROUP_ERROR_RATE = Gauge(
    "ml_group_error_rate",
    "Prediction error rate calculated by Evidently for a sensitive group.",
    ["sex"],
)
DISCRIMINATION_DETECTED = Gauge(
    "ml_discrimination_detected",
    "Whether Evidently detected different outcomes between sex groups.",
)
MONITORING_RUN_SUCCESS = Gauge(
    "ml_monitoring_run_success",
    "Whether the most recent monitoring cycle completed successfully.",
)
MONITORING_ERRORS = Counter(
    "ml_monitoring_errors_total",
    "Number of failed monitoring cycles.",
)


class PredictionModel(Protocol):
    def predict(self, features: pd.DataFrame) -> Any: ...


def simulate_drift(
    data: pd.DataFrame,
    *,
    age_shift: int = 5,
    positive_share: float = 0.8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create reproducible reference and current batches with two drift types."""
    if not 0 < positive_share < 1:
        raise ValueError("positive_share must be between 0 and 1")
    required = set(FEATURE_COLUMNS) | {"target"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    batch_size = max(2, len(data) // 2)
    reference = data.sample(
        n=batch_size,
        replace=len(data) < batch_size,
        random_state=random_state,
    ).reset_index(drop=True)

    positive_count = round(batch_size * positive_share)
    negative_count = batch_size - positive_count
    positive_rows = data.loc[data["target"] == 1]
    negative_rows = data.loc[data["target"] == 0]
    if positive_rows.empty or negative_rows.empty:
        raise ValueError("Both target classes are required to simulate target drift")

    current = pd.concat(
        [
            positive_rows.sample(
                n=positive_count,
                replace=True,
                random_state=random_state,
            ),
            negative_rows.sample(
                n=negative_count,
                replace=True,
                random_state=random_state + 1,
            ),
        ],
        ignore_index=True,
    )
    current = current.sample(frac=1, random_state=random_state).reset_index(drop=True)
    current["age"] = current["age"] + age_shift
    return reference, current


def extract_drift_summary(snapshot: Any) -> dict[str, int | float | bool]:
    """Extract the aggregate drift result from an Evidently snapshot."""
    summary: dict[str, int | float | bool] = {
        "detected": False,
        "drifted_columns_count": 0,
        "drifted_columns_share": 0.0,
    }
    for metric in snapshot.dict().get("metrics", []):
        if "DriftedColumnsCount" not in metric.get("metric_name", ""):
            continue
        value = metric.get("value", {})
        if not isinstance(value, dict):
            continue
        count = int(value.get("count", 0))
        share = float(value.get("share", 0.0))
        threshold = float(metric.get("config", {}).get("drift_share", 0.1))
        summary.update(
            detected=share >= threshold,
            drifted_columns_count=count,
            drifted_columns_share=share,
        )
        break
    return summary


def extract_group_fairness(snapshot: Any) -> dict[str, Any]:
    """Read sex-group selection and error rates calculated by Evidently."""
    groups: dict[str, dict[str, float]] = {}
    column_to_name = {
        "prediction": "selection_rate",
        "prediction_error": "error_rate",
    }
    for metric in snapshot.dict().get("metrics", []):
        config = metric.get("config", {})
        nested_metric = config.get("metric", {})
        metric_name = column_to_name.get(nested_metric.get("column"))
        if metric_name is None or "label" not in config:
            continue
        group = str(config["label"])
        groups.setdefault(group, {})[metric_name] = float(metric["value"])

    expected_metrics = set(column_to_name.values())
    if len(groups) < 2 or any(
        set(values) != expected_metrics for values in groups.values()
    ):
        raise RuntimeError("Evidently did not return complete fairness group metrics")

    selection_rates = [values["selection_rate"] for values in groups.values()]
    error_rates = [values["error_rate"] for values in groups.values()]
    return {
        "sensitive_column": "sex",
        "groups": groups,
        "demographic_parity_difference": max(selection_rates) - min(selection_rates),
        "error_rate_difference": max(error_rates) - min(error_rates),
    }


def build_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    report_dir: Path,
) -> dict[str, int | float | bool]:
    """Run Evidently and persist both human-readable and machine-readable reports."""
    report_dir.mkdir(parents=True, exist_ok=True)
    report = Report(
        [
            DataDriftPreset(
                columns=MONITORED_COLUMNS,
                num_method="jensenshannon",
                cat_method="jensenshannon",
                num_threshold=0.1,
                cat_threshold=0.1,
                drift_share=0.1,
            )
        ],
        include_tests=True,
    )
    snapshot = report.run(
        current_data=current[MONITORED_COLUMNS],
        reference_data=reference[MONITORED_COLUMNS],
    )
    snapshot.save_html(str(report_dir / "data_drift_report.html"))
    (report_dir / "data_drift_report.json").write_text(
        snapshot.json(),
        encoding="utf-8",
    )
    return extract_drift_summary(snapshot)


def build_fairness_report(
    current: pd.DataFrame,
    report_dir: Path,
) -> dict[str, Any]:
    """Use Evidently to compare model outcomes and errors between sex groups."""
    report_dir.mkdir(parents=True, exist_ok=True)
    evaluation = current[["sex", "target", "prediction"]].copy()
    evaluation["prediction_error"] = (
        evaluation["prediction"] != evaluation["target"]
    ).astype(int)

    dataset = Dataset.from_pandas(
        evaluation,
        data_definition=DataDefinition(
            categorical_columns=["sex", "target"],
            numerical_columns=["prediction", "prediction_error"],
        ),
    )
    group_snapshot = Report(
        [
            GroupBy(MeanValue(column="prediction"), "sex"),
            GroupBy(MeanValue(column="prediction_error"), "sex"),
        ]
    ).run(dataset)
    group_snapshot.save_html(str(report_dir / "fairness_by_sex_report.html"))
    (report_dir / "fairness_by_sex_report.json").write_text(
        group_snapshot.json(),
        encoding="utf-8",
    )
    fairness = extract_group_fairness(group_snapshot)

    sex_groups = sorted(evaluation["sex"].dropna().unique())
    if len(sex_groups) != 2:
        raise ValueError(
            "Exactly two sex groups are required for discrimination checks"
        )
    comparison_columns = ["prediction", "prediction_error"]
    reference_group = evaluation.loc[
        evaluation["sex"] == sex_groups[0], comparison_columns
    ]
    current_group = evaluation.loc[
        evaluation["sex"] == sex_groups[1], comparison_columns
    ]
    discrimination_snapshot = Report(
        [
            DataDriftPreset(
                columns=comparison_columns,
                num_method="jensenshannon",
                cat_method="jensenshannon",
                num_threshold=0.1,
                cat_threshold=0.1,
                drift_share=0.5,
            )
        ],
        include_tests=True,
    ).run(current_data=current_group, reference_data=reference_group)
    discrimination_snapshot.save_html(
        str(report_dir / "discrimination_evidently_report.html")
    )
    (report_dir / "discrimination_evidently_report.json").write_text(
        discrimination_snapshot.json(),
        encoding="utf-8",
    )
    discrimination = extract_drift_summary(discrimination_snapshot)
    fairness.update(
        evidently_discrimination_detected=bool(discrimination["detected"]),
        evidently_drifted_outcome_columns=int(discrimination["drifted_columns_count"]),
        evidently_drifted_outcome_share=float(discrimination["drifted_columns_share"]),
        comparison={
            "reference_sex": str(sex_groups[0]),
            "current_sex": str(sex_groups[1]),
            "method": "jensenshannon",
            "threshold": 0.1,
        },
    )
    return fairness


def run_monitoring_cycle(
    model: PredictionModel,
    data_path: Path,
    report_dir: Path,
) -> dict[str, Any]:
    data = pd.read_csv(data_path)
    reference, current = simulate_drift(data)
    reference["prediction"] = model.predict(reference[FEATURE_COLUMNS]).astype(int)
    current["prediction"] = model.predict(current[FEATURE_COLUMNS]).astype(int)

    f1 = float(f1_score(current["target"], current["prediction"], zero_division=0))
    drift = build_drift_report(reference, current, report_dir)
    fairness = build_fairness_report(current, report_dir)

    exported_f1_override = os.getenv("MONITORING_EXPORTED_F1")
    exported_f1 = f1 if not exported_f1_override else float(exported_f1_override)
    if not 0 <= exported_f1 <= 1:
        raise ValueError("MONITORING_EXPORTED_F1 must be between 0 and 1")

    MODEL_F1.set(exported_f1)
    DRIFTED_COLUMNS_SHARE.set(float(drift["drifted_columns_share"]))
    DEMOGRAPHIC_PARITY_DIFFERENCE.set(float(fairness["demographic_parity_difference"]))
    ERROR_RATE_DIFFERENCE.set(float(fairness["error_rate_difference"]))
    for group, metrics in fairness["groups"].items():
        GROUP_SELECTION_RATE.labels(sex=group).set(float(metrics["selection_rate"]))
        GROUP_ERROR_RATE.labels(sex=group).set(float(metrics["error_rate"]))
    DISCRIMINATION_DETECTED.set(
        int(bool(fairness["evidently_discrimination_detected"]))
    )

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_f1": f1,
        "prometheus_exported_f1": exported_f1,
        "drift": drift,
        "fairness": fairness,
        "simulation": {
            "age_shift": 5,
            "reference_positive_share": float(reference["target"].mean()),
            "current_positive_share": float(current["target"].mean()),
        },
    }
    (report_dir / "monitoring_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def load_registered_model() -> PredictionModel:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    model_uri = os.getenv(
        "MONITORING_MODEL_URI",
        "models:/heart_disease_prediction/1",
    )
    mlflow.set_tracking_uri(tracking_uri)
    return cast(PredictionModel, mlflow.pyfunc.load_model(model_uri))


def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    metrics_port = int(os.getenv("MONITORING_PORT", "8001"))
    interval = int(os.getenv("MONITORING_INTERVAL_SECONDS", "60"))
    run_once = os.getenv("MONITORING_RUN_ONCE", "false").lower() == "true"
    data_path = Path(os.getenv("MONITORING_DATA_PATH", "data/heart.csv"))
    report_dir = Path(os.getenv("MONITORING_REPORT_DIR", "reports"))

    start_http_server(metrics_port)
    LOGGER.info("Prometheus metrics are available on port %s", metrics_port)
    model = load_registered_model()

    while True:
        try:
            summary = run_monitoring_cycle(model, data_path, report_dir)
            MONITORING_RUN_SUCCESS.set(1)
            LOGGER.info(
                "Monitoring finished: f1=%.3f, drifted_share=%.3f",
                summary["model_f1"],
                summary["drift"]["drifted_columns_share"],
            )
        except Exception:
            MONITORING_RUN_SUCCESS.set(0)
            MONITORING_ERRORS.inc()
            LOGGER.exception("Monitoring cycle failed")
            if run_once:
                raise

        if run_once:
            return
        time.sleep(interval)


if __name__ == "__main__":
    main()
