"""Обучение PyCaret только на data/splits/reference.csv.

Holdout не читается. log_experiment=True пишет эксперимент в MLflow.
Регистрация в Model Registry и перевод стадий здесь не выполняются.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import mlflow
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from training.prepare import (  # noqa: E402
    assert_training_source,
    load_training_config,
    prepare_training_frame,
)


def _peak_rss_sampler() -> tuple[dict, threading.Event, threading.Thread]:
    peak = {"rss_bytes": psutil.Process().memory_info().rss}
    stop = threading.Event()
    process = psutil.Process()

    def sample() -> None:
        while not stop.is_set():
            peak["rss_bytes"] = max(peak["rss_bytes"], process.memory_info().rss)
            stop.wait(0.5)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    return peak, stop, thread


def train() -> dict:
    root = ROOT
    config = load_training_config(root)
    source = assert_training_source(root / config["reference_path"], root)
    prepared = prepare_training_frame(pd.read_csv(source))
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(tracking_uri)

    from pycaret.classification import compare_models, get_config, pull, save_model, setup

    peak, stop, thread = _peak_rss_sampler()
    setup(
        data=prepared,
        target=config["target"],
        session_id=int(config["session_id"]),
        fold=int(config["fold"]),
        fold_strategy=config["fold_strategy"],
        train_size=float(config["train_size"]),
        data_split_stratify=True,
        n_jobs=int(config["n_jobs"]),
        log_experiment=True,
        experiment_name=config["experiment_name"],
        html=False,
        verbose=False,
        system_log=str(root / "logs" / "pycaret.log"),
        profile=False,
    )
    observed_labels = sorted(int(value) for value in get_config("y").unique())
    positive_label = observed_labels[-1]
    if positive_label != int(config["positive_class"]):
        stop.set()
        thread.join(timeout=2)
        raise RuntimeError(
            "PyCaret берёт последнюю метку как положительный класс, "
            f"получено {positive_label}, ожидалось {config['positive_class']}"
        )
    feature_names = [str(column) for column in get_config("X").columns]
    if "row_id" in feature_names or config["target"] in feature_names:
        stop.set()
        thread.join(timeout=2)
        raise RuntimeError("В матрицу признаков попало служебное поле")

    best = compare_models(
        include=list(config["include_models"]),
        sort=config["sort_metric"],
        n_select=1,
    )
    comparison = pull()
    saved = save_model(best, str(root / config["model_path"]), verbose=False)
    model_path = saved[-1] if isinstance(saved, tuple) else saved
    stop.set()
    thread.join(timeout=2)

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(config["experiment_name"])
    if experiment is None:
        raise RuntimeError("Эксперимент обучения не появился в MLflow")
    runs = client.search_runs(experiment_ids=[experiment.experiment_id], max_results=100)
    metric_names = sorted({key for run in runs for key in run.data.metrics})
    if not metric_names:
        raise RuntimeError("В эксперименте обучения нет метрик MLflow")

    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    comparison_path = reports / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    best_row = comparison.iloc[0].to_dict()
    summary = {
        "reference_path": config["reference_path"],
        "rows_passed_to_setup": int(len(prepared)),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "session_id": int(config["session_id"]),
        "fold": int(config["fold"]),
        "fold_strategy": config["fold_strategy"],
        "train_size": float(config["train_size"]),
        "sort_metric": config["sort_metric"],
        "n_jobs": int(config["n_jobs"]),
        "include_models": list(config["include_models"]),
        "positive_label_observed": positive_label,
        "positive_label_name": config["positive_label"],
        "best_model_name": str(best_row.get("Model")),
        "best_model_id": str(best_row.get("Model")).strip(),
        "best_model_type": type(best).__name__,
        "best_model_metrics": {
            key: _json_value(value)
            for key, value in best_row.items()
            if key not in {"Model"}
        },
        "hyperparameters": _json_ready(best.get_params()),
        "model_path": str(model_path),
        "comparison_path": "reports/model_comparison.csv",
        "tracking_uri": tracking_uri,
        "experiment_name": config["experiment_name"],
        "experiment_id": experiment.experiment_id,
        "run_count": len(runs),
        "logged_metric_names": metric_names,
        "peak_rss_bytes": int(peak["rss_bytes"]),
        "holdout_used": False,
    }
    summary_path = reports / "training_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _json_value(value):
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            return str(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return value


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return _json_ready(value.item())
        except Exception:
            return str(value)
    return str(value)


def main() -> None:
    summary = train()
    print(f"best_model={summary['best_model_name']}")
    print(f"experiment_id={summary['experiment_id']}")
    print(f"run_count={summary['run_count']}")
    print(f"peak_rss_bytes={summary['peak_rss_bytes']}")
    print(f"model_path={summary['model_path']}")


if __name__ == "__main__":
    main()
