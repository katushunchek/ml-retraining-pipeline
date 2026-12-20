"""Решение о стадии по уже сохранённым метрикам. Обучение здесь не выполняется."""

from __future__ import annotations

DUMMY_RUN_NAME = "Dummy Classifier"
STAGING_STAGE = "Staging"


def select_best_run(runs: list[dict]) -> dict:
    """Возвращает единственный run с максимальным Recall.

    Run без Recall, включая родительский run PyCaret, в выбор не входит.
    """
    scored = [run for run in runs if run.get("recall") is not None]
    if not scored:
        raise ValueError("В сохранённом эксперименте нет run с метрикой Recall")
    best_recall = max(float(run["recall"]) for run in scored)
    winners = [run for run in scored if float(run["recall"]) == best_recall]
    if len(winners) != 1:
        raise ValueError("Несколько run имеют одинаковый максимальный Recall")
    return winners[0]


def find_dummy_recall(runs: list[dict]) -> float | None:
    """Recall dummy из того же сравнения. Нет единственного такого run — метрики недостаточно."""
    matches = [
        run
        for run in runs
        if run.get("run_name") == DUMMY_RUN_NAME and run.get("recall") is not None
    ]
    if len(matches) != 1:
        return None
    return float(matches[0]["recall"])


def staging_decision(model_recall: float | None, dummy_recall: float | None) -> dict:
    """Допуск в Staging: Recall модели должен быть выше Recall dummy.

    Этот шаг не переводит модель в Production. Если одного из чисел нет,
    стадия не назначается.
    """
    if model_recall is None or dummy_recall is None:
        return {
            "stage": None,
            "admitted": False,
            "reason": (
                "В сохранённых метриках сравнения нет пары Recall модели и "
                "Recall dummy-классификатора"
            ),
        }
    if float(model_recall) > float(dummy_recall):
        return {
            "stage": STAGING_STAGE,
            "admitted": True,
            "reason": (
                f"Recall модели {float(model_recall)} выше Recall dummy "
                f"{float(dummy_recall)}"
            ),
        }
    return {
        "stage": None,
        "admitted": False,
        "reason": (
            f"Recall модели {float(model_recall)} не выше Recall dummy "
            f"{float(dummy_recall)}"
        ),
    }
