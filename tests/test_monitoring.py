from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from monitoring import monitor

ROOT = Path(__file__).resolve().parents[1]


def test_simulate_drift_changes_age_and_target_distribution() -> None:
    data = pd.read_csv(ROOT / "data" / "heart.csv")

    reference, current = monitor.simulate_drift(data)

    assert len(reference) == len(current) == len(data) // 2
    assert current["target"].mean() == pytest.approx(0.8, abs=0.01)
    assert current["target"].mean() > reference["target"].mean()
    assert current["age"].min() >= data["age"].min() + 5


def test_evidently_detects_discrimination_by_sex(tmp_path: Path) -> None:
    data = pd.DataFrame(
        {
            "sex": [0, 0, 1, 1],
            "target": [1, 0, 1, 0],
            "prediction": [1, 0, 0, 0],
        }
    )

    result = monitor.build_fairness_report(data, tmp_path)

    assert result["groups"]["0"]["selection_rate"] == 0.5
    assert result["groups"]["1"]["selection_rate"] == 0.0
    assert result["demographic_parity_difference"] == 0.5
    assert result["error_rate_difference"] == 0.5
    assert result["evidently_discrimination_detected"] is True
    assert (tmp_path / "fairness_by_sex_report.html").is_file()
    assert (tmp_path / "discrimination_evidently_report.html").is_file()


def test_extract_drift_summary() -> None:
    snapshot = SimpleNamespace(
        dict=lambda: {
            "metrics": [
                {
                    "metric_name": "evidently:metric:DriftedColumnsCount",
                    "config": {"drift_share": 0.1},
                    "value": {"count": 2, "share": 0.2},
                }
            ]
        }
    )

    assert monitor.extract_drift_summary(snapshot) == {
        "detected": True,
        "drifted_columns_count": 2,
        "drifted_columns_share": 0.2,
    }


def test_simulate_drift_validates_target_classes() -> None:
    data = pd.read_csv(ROOT / "data" / "heart.csv").assign(target=1)

    with pytest.raises(ValueError, match="Both target classes"):
        monitor.simulate_drift(data)
