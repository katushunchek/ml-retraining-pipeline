"""Подготовка reference.csv к PyCaret. Holdout не читается."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from data.split_dataset import ID_COLUMN, TARGET_COLUMN, model_feature_columns

REFERENCE_PATH = Path("data/splits/reference.csv")
HOLDOUT_PATH = Path("data/splits/holdout.csv")


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_training_config(root: Path | None = None) -> dict:
    root = project_root() if root is None else root
    config_path = root / "configs" / "training.yaml"
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["sort_metric"] != "Recall":
        raise ValueError("Основная метрика архитектуры — Recall")
    if int(config["positive_class"]) != 1:
        raise ValueError("Положительный класс malignant должен иметь метку 1")
    if int(config["session_id"]) != 42:
        raise ValueError("session_id должен быть 42")
    if int(config["n_jobs"]) != 1:
        raise ValueError("n_jobs должен быть 1")
    return config


def assert_training_source(path: Path, root: Path | None = None) -> Path:
    root = project_root() if root is None else root
    resolved = path.resolve()
    reference = (root / REFERENCE_PATH).resolve()
    holdout = (root / HOLDOUT_PATH).resolve()
    raw = (root / "data" / "raw" / "breast_cancer.csv").resolve()
    if resolved == holdout:
        raise ValueError("holdout.csv нельзя использовать для обучения и подбора моделей")
    if resolved == raw:
        raise ValueError("Обучение читает reference.csv, а не исходный датасет")
    if resolved != reference:
        raise ValueError(f"Обучение разрешено только для {reference}")
    return resolved


def prepare_training_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if ID_COLUMN not in frame.columns or TARGET_COLUMN not in frame.columns:
        raise ValueError("В выборке нет row_id или target")
    features = model_feature_columns(list(frame.columns))
    if len(features) != 30:
        raise ValueError(f"Ожидалось 30 признаков, получено {len(features)}")
    if int(frame[features + [TARGET_COLUMN]].isna().sum().sum()) != 0:
        raise ValueError("В обучающей выборке есть пропуски")
    prepared = frame.loc[:, features + [TARGET_COLUMN]].copy()
    if ID_COLUMN in prepared.columns:
        raise ValueError("row_id попал в признаки модели")
    labels = set(prepared[TARGET_COLUMN].astype(int).unique())
    if not labels.issubset({0, 1}) or 1 not in labels:
        raise ValueError("В reference нет обеих меток модели, включая malignant=1")
    return prepared
