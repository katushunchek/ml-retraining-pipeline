"""Изолированная регистрация кандидата. Рабочий Registry не используется."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.candidate import train_candidate  # noqa: E402


def _frame(mode: str) -> pd.DataFrame:
    rng = np.random.default_rng(42 if mode == "signal" else 7)
    if mode == "signal":
        target = np.repeat([0, 1], 40)
        first = target + rng.normal(0, 0.15, 80)
    else:
        target = np.array([1] * 70 + [0] * 10)
        first = rng.normal(size=80)
    return pd.DataFrame(
        {
            "x1": first,
            "x2": rng.normal(size=80),
            "x3": rng.normal(size=80),
            "x4": rng.normal(size=80),
            "target": target,
        }
    )


def _train(tmp_path: Path, mode: str) -> dict:
    frame = _frame(mode)
    return train_candidate(
        frame,
        target="target",
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_dir=tmp_path / "artifacts",
        experiment_name=f"synthetic_{mode}",
        registered_name=f"synthetic_{mode}",
        include_models=["lr"],
        session_id=42,
        fold=2,
        n_jobs=1,
    )


def test_candidate_above_dummy_is_registered_in_staging(tmp_path: Path) -> None:
    summary = _train(tmp_path, "signal")
    assert summary["admitted"] is True
    assert summary["registered"] is True
    assert summary["stage"] == "Staging"
    assert summary["version"] == "1"
    assert summary["production_changed"] is False
    assert summary["holdout_used"] is False
    assert summary["model_recall"] > summary["dummy_recall"]


def test_candidate_not_above_dummy_is_not_registered(tmp_path: Path) -> None:
    summary = _train(tmp_path, "majority")
    assert summary["admitted"] is False
    assert summary["registered"] is True
    assert summary["stage"] in {None, "None"}
    assert summary["version"] == "1"
    assert summary["production_changed"] is False
