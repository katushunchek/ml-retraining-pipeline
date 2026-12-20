"""Baseline DummyClassifier и его сравнение с CV Recall модели."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from registry.baseline import most_frequent_dummy_recall  # noqa: E402
from registry.gate import staging_decision  # noqa: E402
from training.prepare import prepare_training_frame  # noqa: E402

SCHEME = {
    "train_size": 0.8,
    "session_id": 42,
    "fold": 5,
    "positive_class": 1,
    "fold_strategy": "stratifiedkfold",
}


def _frame(negative: int, positive: int) -> pd.DataFrame:
    rows = negative + positive
    return pd.DataFrame(
        {
            "x": range(rows),
            "target": [0] * negative + [1] * positive,
        }
    )


def test_dummy_recall_is_zero_when_negative_class_is_majority() -> None:
    result = most_frequent_dummy_recall(_frame(80, 20), SCHEME)
    assert result["scheme"]["fold"] == 5
    assert result["scheme"]["fold_shuffle"] is False
    assert result["scheme"]["session_id"] == 42
    assert result["fold_recalls"] == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert result["recall_rounded"] == 0.0
    assert result["train_rows"] + result["internal_test_rows"] == result["reference_rows"]
    assert result["internal_test_scored"] is False


def test_dummy_recall_is_one_when_positive_class_is_majority() -> None:
    result = most_frequent_dummy_recall(_frame(20, 80), SCHEME)
    assert result["recall_rounded"] == 1.0


def test_reference_dummy_uses_train_split_and_opens_staging() -> None:
    frame = prepare_training_frame(pd.read_csv(ROOT / "data" / "splits" / "reference.csv"))
    result = most_frequent_dummy_recall(frame, SCHEME)
    assert result["reference_rows"] == 455
    assert result["train_rows"] == 364
    assert result["internal_test_rows"] == 91
    assert result["recall_rounded"] == 0.0
    decision = staging_decision(0.9484, result["recall_rounded"])
    assert decision["admitted"] is True
    assert decision["stage"] == "Staging"
