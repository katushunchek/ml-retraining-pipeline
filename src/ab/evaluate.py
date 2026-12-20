"""Независимая оценка Production и Staging на одном и том же holdout.

Модуль только считает метрики. Стадии Registry он не меняет.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

HOLDOUT_MIN_FOR_CLAIM = 30
MIN_DISCORDANT_FOR_CLAIM = 25


def score_binary(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    labels = np.asarray(y_true).astype(int)
    predicted = np.asarray(y_pred).astype(int)
    probability = np.asarray(y_proba, dtype=float)
    if not np.isfinite(probability).all():
        raise ValueError("Вероятности модели содержат NaN или бесконечность")
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    return {
        "n": int(len(labels)),
        "recall": float(recall_score(labels, predicted, pos_label=1, zero_division=0)),
        "precision": float(precision_score(labels, predicted, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "f1": float(f1_score(labels, predicted, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probability)),
        "confusion_matrix": matrix.tolist(),
    }


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Точный Мак-Немар по правильности пары предсказаний."""
    truth = np.asarray(y_true).astype(int)
    correct_a = np.asarray(pred_a).astype(int) == truth
    correct_b = np.asarray(pred_b).astype(int) == truth
    b_only = int(np.sum(~correct_a & correct_b))
    a_only = int(np.sum(correct_a & ~correct_b))
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(b_only, discordant, 0.5, alternative="two-sided").pvalue)
    favors = "none"
    if b_only > a_only:
        favors = "B"
    elif a_only > b_only:
        favors = "A"
    claimed = len(truth) >= HOLDOUT_MIN_FOR_CLAIM and discordant >= MIN_DISCORDANT_FOR_CLAIM
    if claimed:
        reason = "Несогласных пар достаточно для заявления о значимости"
    else:
        reason = (
            "Несогласных пар меньше 25 или выборка короче 30: "
            "p-value показан, значимость не заявляется"
        )
    return {
        "n": int(len(truth)),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": discordant,
        "p_value": p_value,
        "favors": favors,
        "significance_claimed": claimed,
        "reason": reason,
    }


def mcnemar_positive_class(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Точный Мак-Немар только по объектам положительного класса, то есть по Recall."""
    truth = np.asarray(y_true).astype(int)
    mask = truth == 1
    result = mcnemar_exact(truth[mask], np.asarray(pred_a)[mask], np.asarray(pred_b)[mask])
    result["subset"] = "positive_class"
    result["positive_n"] = int(mask.sum())
    return result


def promotion_decision(metrics_a: dict, metrics_b: dict, paired: dict) -> dict:
    recall_b_higher = metrics_b["recall"] > metrics_a["recall"]
    if not paired["significance_claimed"]:
        decision = "EXTEND_TEST" if recall_b_higher else "KEEP_PRODUCTION"
        return {
            "promote": False,
            "decision": decision,
            "reason": paired["reason"],
        }
    if (
        paired["favors"] == "B"
        and paired["p_value"] < 0.05
        and recall_b_higher
    ):
        return {
            "promote": True,
            "decision": "PROMOTE",
            "reason": "Recall B выше и точный Мак-Немар на уровне 0.05 в пользу B",
        }
    return {
        "promote": False,
        "decision": "KEEP_PRODUCTION",
        "reason": "Условие перевода в Production не выполнено",
    }


def positive_probability(model, frame: pd.DataFrame) -> np.ndarray:
    estimator = model.named_steps["trained_model"]
    proba = np.asarray(model.predict_proba(frame), dtype=float)
    index = list(estimator.classes_).index(1)
    return proba[:, index]


def evaluate_pair(models: dict, features: pd.DataFrame, labels: pd.Series) -> dict:
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("В признаках оценки есть NaN или бесконечность")
    if labels.isna().any():
        raise ValueError("Для оценки нужен target. Подставлять предсказания как метки нельзя")
    y_true = labels.to_numpy(dtype=int)
    scored = {}
    predictions = {}
    for slot, model in models.items():
        predicted = model.predict(features)
        probability = positive_probability(model, features)
        scored[slot] = score_binary(y_true, predicted, probability)
        predictions[slot] = predicted
    paired_all = mcnemar_exact(y_true, predictions["A"], predictions["B"])
    paired = mcnemar_positive_class(y_true, predictions["A"], predictions["B"])
    decision = promotion_decision(scored["A"], scored["B"], paired)
    counts = {str(int(label)): int((y_true == label).sum()) for label in (0, 1)}
    return {
        "n": int(len(y_true)),
        "class_counts": counts,
        "production": scored["A"],
        "staging": scored["B"],
        "metric_differences": {
            name: float(scored["B"][name] - scored["A"][name])
            for name in ("recall", "precision", "accuracy", "f1", "roc_auc")
        },
        "mcnemar": paired,
        "mcnemar_all_rows": paired_all,
        "promotion": decision,
        "decision": decision["decision"],
        "production_changed": False,
        "holdout_used_for_training": False,
        "holdout_used_for_psi": False,
    }


def write_report(result: dict, directory: Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "holdout_evaluation.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Независимая оценка holdout",
        "",
        f"Наблюдений: {result['n']}. Production этим отчётом не менялся.",
        "",
        "| Метрика | Production | Staging | Разница B-A |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in ("recall", "precision", "accuracy", "f1", "roc_auc"):
        lines.append(
            "| {name} | {prod:.4f} | {stage:.4f} | {delta:.4f} |".format(
                name=name,
                prod=result["production"][name],
                stage=result["staging"][name],
                delta=result["metric_differences"][name],
            )
        )
    lines.extend(
        [
            "",
            f"Мак-Немар по положительному классу, p-value: {result['mcnemar']['p_value']:.4f}. {result['mcnemar']['reason']}",
            f"Решение о Production: {result['decision']}. {result['promotion']['reason']}",
            "",
        ]
    )
    (directory / "holdout_evaluation.md").write_text("\n".join(lines), encoding="utf-8")
    return path
