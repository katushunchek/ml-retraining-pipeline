"""Чистые решения DAG: порог PSI и защита holdout."""

from __future__ import annotations

from pathlib import Path

SCHEDULE = "0 6 * * *"
PSI_THRESHOLD = 0.2
RETRAIN_TASK_ID = "retrain_candidate"
SKIP_TASK_ID = "skip_retraining"
PROTECTED_TRAINING_NAMES = {"holdout.csv", "breast_cancer.csv"}


def branch_name(max_psi: float, sample_sufficient: bool) -> str:
    if sample_sufficient and float(max_psi) > PSI_THRESHOLD:
        return RETRAIN_TASK_ID
    return SKIP_TASK_ID


def assert_training_frame_allowed(path: Path) -> Path:
    resolved = Path(path).resolve()
    if resolved.name in PROTECTED_TRAINING_NAMES:
        raise ValueError(f"{resolved.name} нельзя использовать для обучения и PSI")
    return resolved
