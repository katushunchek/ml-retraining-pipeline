"""Recall DummyClassifier на той же схеме, что и CV LightGBM.

Считается только обучающая часть reference после внутреннего разбиения PyCaret.
Отложенные 20% этой выборки и holdout в метрику не входят.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

TARGET = "target"


def cv_scheme(config: dict) -> dict:
    """Фактическая схема setup(), включая значения по умолчанию, которых нет в yaml."""
    return {
        "dataset": "data/splits/reference.csv",
        "train_size": float(config["train_size"]),
        "data_split_shuffle": True,
        "data_split_stratify": True,
        "session_id": int(config["session_id"]),
        "fold": int(config["fold"]),
        "fold_strategy": "stratifiedkfold",
        "fold_shuffle": False,
        "positive_label": int(config["positive_class"]),
        "metric": "Recall",
        "aggregation": "mean",
        "display_decimals": 4,
        "dummy_strategy": "most_frequent",
    }


def most_frequent_dummy_recall(frame: pd.DataFrame, config: dict) -> dict:
    """Средний Recall most-frequent dummy на фолдах обучающей части."""
    scheme = cv_scheme(config)
    if TARGET not in frame.columns:
        raise ValueError("В выборке нет target")
    if scheme["positive_label"] not in set(frame[TARGET].astype(int)):
        raise ValueError("В выборке нет положительного класса")

    train, internal_test = train_test_split(
        frame,
        train_size=scheme["train_size"],
        stratify=frame[TARGET],
        random_state=scheme["session_id"],
        shuffle=scheme["data_split_shuffle"],
    )
    features = train.drop(columns=[TARGET])
    labels = train[TARGET].astype(int)
    cv = StratifiedKFold(
        n_splits=scheme["fold"],
        shuffle=scheme["fold_shuffle"],
    )
    scorer = make_scorer(recall_score, pos_label=scheme["positive_label"])
    scores = cross_validate(
        DummyClassifier(strategy=scheme["dummy_strategy"]),
        features,
        labels,
        cv=cv,
        scoring={"Recall": scorer},
        n_jobs=1,
    )
    fold_recalls = [float(value) for value in scores["test_Recall"]]
    recall_mean = float(np.mean(fold_recalls))
    return {
        "scheme": scheme,
        "reference_rows": int(len(frame)),
        "train_rows": int(len(train)),
        "internal_test_rows": int(len(internal_test)),
        "train_class_counts": {
            str(label): int(count) for label, count in labels.value_counts().sort_index().items()
        },
        "fold_recalls": fold_recalls,
        "recall_mean": recall_mean,
        "recall_rounded": float(np.round(recall_mean, scheme["display_decimals"])),
        "internal_test_scored": False,
    }
