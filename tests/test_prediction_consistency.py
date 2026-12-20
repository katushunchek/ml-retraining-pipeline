"""Одинаковый кадр для Registry, локального pkl и функции Flask.

Тест читает живой Registry и не пишет в него.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import mlflow.sklearn
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlflow_config import tracking_uri  # noqa: E402
from serving.app import _features_frame, _positive_probability  # noqa: E402

SAVED = {
    0: {"prediction": 1, "probability": 0.9999999999999998},
    294: {"prediction": 0, "probability": 0.0002306136266040291},
}


def _frame_for(row_id: int, feature_names: list[str]) -> pd.DataFrame:
    reference = pd.read_csv(ROOT / "data" / "splits" / "reference.csv")
    row = reference.loc[reference["row_id"] == row_id].iloc[0]
    payload = {"features": {name: float(row[name]) for name in feature_names}}
    return _features_frame(payload, feature_names)


def _score(model, frame: pd.DataFrame) -> tuple[int, float]:
    prediction = int(model.predict(frame)[0])
    probability = float(_positive_probability(model, frame))
    return prediction, probability


def test_three_paths_agree_on_row_0_and_row_294() -> None:
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    registry = mlflow.sklearn.load_model("models:/breast_cancer_classifier/Production")
    local = joblib.load(ROOT / "models" / "logistic_regression_baseline.pkl")
    registry_names = list(registry.named_steps["numerical_imputer"].include)
    local_names = list(local.named_steps["numerical_imputer"].include)
    assert registry_names == local_names
    assert len(registry_names) == 30
    assert list(registry.named_steps["trained_model"].classes_) == [0, 1]
    assert list(local.named_steps["trained_model"].classes_) == [0, 1]

    for row_id, expected in SAVED.items():
        frame = _frame_for(row_id, registry_names)
        assert list(frame.columns) == registry_names
        assert list(frame.dtypes.unique()) == [np.dtype("float64")]
        registry_score = _score(registry, frame)
        local_score = _score(local, frame)
        assert registry_score == local_score
        assert registry_score[0] == expected["prediction"]
        assert np.isclose(registry_score[1], expected["probability"], rtol=0.0, atol=1e-15)
