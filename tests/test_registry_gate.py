"""Вспомогательная логика регистрации: выбор run и допуск в Staging."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from registry.gate import find_dummy_recall, select_best_run, staging_decision  # noqa: E402


RUNS = [
    {"run_id": "parent", "run_name": "Session Initialized", "recall": None},
    {"run_id": "tree", "run_name": "Decision Tree Classifier", "recall": 0.8746},
    {"run_id": "lightgbm", "run_name": "Light Gradient Boosting Machine", "recall": 0.9484},
    {"run_id": "forest", "run_name": "Random Forest Classifier", "recall": 0.941},
]


def test_best_run_is_highest_recall_and_ignores_parent() -> None:
    best = select_best_run(RUNS)
    assert best["run_id"] == "lightgbm"
    assert best["recall"] == 0.9484


def test_tied_recall_is_rejected() -> None:
    tied = [
        {"run_id": "a", "run_name": "A", "recall": 0.9},
        {"run_id": "b", "run_name": "B", "recall": 0.9},
    ]
    with pytest.raises(ValueError, match="одинаковый"):
        select_best_run(tied)


def test_missing_dummy_blocks_staging() -> None:
    assert find_dummy_recall(RUNS) is None
    decision = staging_decision(0.9484, None)
    assert decision["admitted"] is False
    assert decision["stage"] is None


def test_model_above_dummy_goes_to_staging() -> None:
    runs = RUNS + [{"run_id": "dummy", "run_name": "Dummy Classifier", "recall": 0.0}]
    decision = staging_decision(select_best_run(runs)["recall"], find_dummy_recall(runs))
    assert decision["admitted"] is True
    assert decision["stage"] == "Staging"


def test_model_not_above_dummy_stays_unstaged() -> None:
    decision = staging_decision(0.2, 0.2)
    assert decision["admitted"] is False
    assert decision["stage"] is None
