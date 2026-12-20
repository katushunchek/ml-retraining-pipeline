"""Короткая проверка log_experiment=True на синтетических данных.

Датасет задания и holdout не используются. Если PyCaret не записывает
эксперимент в MLflow 2.16.0, скрипт сохраняет traceback и завершается с ошибкой.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mlflow_config import tracking_uri  # noqa: E402

PROBE_EXPERIMENT = "pycaret_mlflow_probe"


def synthetic_frame() -> pd.DataFrame:
    rows = []
    for index in range(80):
        label = 1 if index % 3 == 0 else 0
        rows.append(
            {
                "x1": float(index % 5),
                "x2": float((index * 2) % 7),
                "x3": float(label),
                "target": label,
            }
        )
    return pd.DataFrame(rows)


def run_probe() -> dict:
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    frame = synthetic_frame()
    from pycaret.classification import compare_models, setup

    setup(
        data=frame,
        target="target",
        session_id=42,
        fold=2,
        fold_strategy="stratifiedkfold",
        train_size=0.8,
        n_jobs=1,
        log_experiment=True,
        experiment_name=PROBE_EXPERIMENT,
        html=False,
        verbose=False,
        system_log=False,
        profile=False,
    )
    compare_models(include=["lr"], sort="Recall", n_select=1)
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(PROBE_EXPERIMENT)
    if experiment is None:
        raise RuntimeError(f"Эксперимент {PROBE_EXPERIMENT} не появился в MLflow")
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        max_results=50,
    )
    metric_names = sorted({key for run in runs for key in run.data.metrics})
    if not runs or not metric_names:
        raise RuntimeError("Эксперимент есть, но метрик PyCaret в нём нет")
    return {
        "tracking_uri": uri,
        "experiment_id": experiment.experiment_id,
        "run_count": len(runs),
        "metric_names": metric_names,
        "artifact_uri": runs[0].info.artifact_uri,
    }


def main() -> None:
    error_path = ROOT / "reports" / "mlflow_probe_error.txt"
    try:
        summary = run_probe()
    except Exception:
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"probe_failed={error_path.as_posix()}")
        raise
    if error_path.exists():
        error_path.unlink()
    print(f"experiment_id={summary['experiment_id']}")
    print(f"run_count={summary['run_count']}")
    print(f"metric_count={len(summary['metric_names'])}")
    print(f"artifact_uri={summary['artifact_uri']}")


if __name__ == "__main__":
    main()
