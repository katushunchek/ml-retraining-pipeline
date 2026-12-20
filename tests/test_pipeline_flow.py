"""Ветка PSI, отказ писать в рабочий Registry и оценка A/B без смены стадии."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ab.evaluate import evaluate_pair, mcnemar_exact, promotion_decision, score_binary  # noqa: E402
from pipeline.decisions import SCHEDULE, branch_name  # noqa: E402
from training.retrain_entry import assert_isolated_uri, run_entry  # noqa: E402


class TinyModel:
    def __init__(self, label: int):
        self.named_steps = {
            "trained_model": type("Estimator", (), {"classes_": [0, 1]})(),
        }
        self.label = label

    def predict(self, frame: pd.DataFrame):
        return np.full(len(frame), self.label)

    def predict_proba(self, frame: pd.DataFrame):
        column = 0.9 if self.label == 1 else 0.1
        return np.tile([1.0 - column, column], (len(frame), 1))


def test_dag_file_parses_and_names_both_branches() -> None:
    source = (ROOT / "dags" / "drift_retraining.py").read_text(encoding="utf-8")
    compile(source, "dags/drift_retraining.py", "exec")
    assert "schedule=SCHEDULE" in source
    assert "SKIP_TASK_ID" in source
    assert "RETRAIN_TASK_ID" in source
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "SequentialExecutor" in compose
    assert "Dockerfile.airflow" in compose
    assert "linux/arm64" in compose
    assert "libgomp1" in dockerfile
    assert "pycaret" not in dockerfile.lower() or "pipeline.txt" in dockerfile
    airflow_docker = (ROOT / "Dockerfile.airflow").read_text(encoding="utf-8")
    assert "apache/airflow:2.11.2-python3.11" in airflow_docker
    assert "import pycaret" not in airflow_docker.lower()
    assert "pip install" in airflow_docker
    assert "apache-airflow-providers-docker==4.5.2" in airflow_docker
    dag = (ROOT / "dags" / "drift_retraining.py").read_text(encoding="utf-8")
    assert "DockerOperator" in dag


def test_no_drift_cycle_does_not_train(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "row_id": np.arange(40),
            "x": np.linspace(0.0, 1.0, 40),
            "target": np.tile([0, 1], 20),
        }
    )
    path = tmp_path / "reference_like.csv"
    frame.to_csv(path, index=False)
    result = run_entry(path, path, "http://127.0.0.1:5001", tmp_path / "artifacts")
    assert result["training_executed"] is False


def test_schedule_and_branch_ids() -> None:
    assert SCHEDULE == "0 6 * * *"
    assert branch_name(0.05, True) == "skip_retraining"
    assert branch_name(0.2, True) == "skip_retraining"
    assert branch_name(0.21, True) == "retrain_candidate"
    assert branch_name(0.9, False) == "skip_retraining"


def test_production_registry_is_closed() -> None:
    with pytest.raises(RuntimeError, match="закрыт"):
        assert_isolated_uri("http://127.0.0.1:5001")
    with pytest.raises(RuntimeError, match="mlflow.db"):
        assert_isolated_uri("sqlite:///mlflow/mlflow.db")
    with pytest.raises(RuntimeError, match="sqlite"):
        assert_isolated_uri("http://127.0.0.1:5999")


def test_metrics_and_promotion_do_not_claim_small_disagreement() -> None:
    labels = np.array([0, 1, 1, 0])
    pred = np.array([0, 1, 0, 0])
    proba = np.array([0.2, 0.8, 0.4, 0.1])
    metrics = score_binary(labels, pred, proba)
    assert metrics["n"] == 4
    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]
    paired = mcnemar_exact(labels, pred, pred)
    assert paired["discordant"] == 0
    assert paired["significance_claimed"] is False
    decision = promotion_decision(metrics, metrics, paired)
    assert decision["promote"] is False


def test_pair_evaluation_uses_the_same_rows() -> None:
    features = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4]})
    labels = pd.Series([0, 1, 1, 0])
    result = evaluate_pair(
        {"A": TinyModel(0), "B": TinyModel(1)},
        features,
        labels,
    )
    assert result["n"] == 4
    assert result["production_changed"] is False
    assert result["holdout_used_for_training"] is False
    assert result["holdout_used_for_psi"] is False
    assert result["promotion"]["promote"] is False
    with pytest.raises(ValueError, match="target"):
        evaluate_pair({"A": TinyModel(0), "B": TinyModel(1)}, features, pd.Series([np.nan, 1, 1, 0]))
