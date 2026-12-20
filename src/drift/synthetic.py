"""Синтетический сдвиг для тестов. Реальные CSV проекта не перезаписываются."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROTECTED_NAMES = {
    "breast_cancer.csv",
    "reference.csv",
    "holdout.csv",
    "current.csv",
}


def shifted_copy(
    frame: pd.DataFrame,
    feature: str,
    *,
    mode: str,
    magnitude: float,
) -> pd.DataFrame:
    if feature not in frame.columns:
        raise ValueError(f"В кадре нет признака {feature}")
    if mode not in {"add", "scale"}:
        raise ValueError("mode должен быть add или scale")
    copied = frame.copy()
    values = copied[feature].astype(float)
    if mode == "add":
        copied[feature] = values + float(magnitude)
    else:
        copied[feature] = values * float(magnitude)
    return copied


def write_synthetic(frame: pd.DataFrame, path: Path) -> Path:
    destination = Path(path).resolve()
    if destination.name in PROTECTED_NAMES:
        raise ValueError(f"Синтетический drift нельзя записывать в {destination.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return destination
