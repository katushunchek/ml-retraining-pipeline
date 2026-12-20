"""Обучение кандидата PyCaret и регистрация в указанный tracking URI.

Стадия Production этим модулем не меняется. Holdout не читается.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from registry.baseline import most_frequent_dummy_recall  # noqa: E402
from registry.gate import staging_decision  # noqa: E402


def library_versions() -> dict:
    import lightgbm
    import mlflow
    import numpy
    import pandas
    import pycaret
    import sklearn

    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "pycaret": pycaret.__version__,
        "mlflow": mlflow.__version__,
    }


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


def _metric_map(table) -> dict:
    row = table.iloc[0]
    found = {}
    for name in ("Accuracy", "AUC", "Recall", "Prec.", "F1", "Kappa", "MCC"):
        if name in table.columns:
            found[name] = float(row[name])
    if "Recall" not in found:
        raise RuntimeError("В таблице PyCaret нет колонки Recall")
    return found


def _ensure_experiment(client, experiment_name: str, tracking_uri: str, artifact_dir: Path) -> None:
    if client.get_experiment_by_name(experiment_name) is not None:
        return
    if tracking_uri.startswith("http://") or tracking_uri.startswith("https://"):
        client.create_experiment(experiment_name)
        return
    artifact_dir.mkdir(parents=True, exist_ok=True)
    client.create_experiment(experiment_name, artifact_location=artifact_dir.resolve().as_uri())


def train_candidate(
    frame,
    *,
    target: str,
    tracking_uri: str,
    artifact_dir: Path,
    experiment_name: str,
    registered_name: str,
    include_models: list[str],
    session_id: int = 42,
    fold: int = 2,
    train_size: float = 0.8,
    positive_class: int = 1,
    n_jobs: int = 1,
    model_path: Path | None = None,
    comparison_path: Path | None = None,
    archive_existing_staging: bool = False,
) -> dict:
    """Сравнить модели, сохранить артефакт и зарегистрировать кандидата.

    В Staging версия переходит только если Recall выше dummy.
    Регистрация выполняется и при отказе gate, чтобы отказ был виден в Registry.
    """
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    from pycaret.classification import compare_models, get_config, load_model, pull, save_model, setup

    if target not in frame.columns:
        raise ValueError("В обучающем кадре нет target")
    work = frame.drop(columns=["row_id"], errors="ignore").copy()
    labels = {int(value) for value in work[target].astype(int).unique()}
    if positive_class not in labels:
        raise ValueError("В обучающем кадре нет положительного класса 1")
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    previous_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    try:
        return _train_candidate_body(
            work,
            target=target,
            tracking_uri=tracking_uri,
            artifact_dir=artifact_dir,
            experiment_name=experiment_name,
            registered_name=registered_name,
            include_models=include_models,
            session_id=session_id,
            fold=fold,
            train_size=train_size,
            positive_class=positive_class,
            n_jobs=n_jobs,
            model_path=model_path,
            comparison_path=comparison_path,
            archive_existing_staging=archive_existing_staging,
        )
    finally:
        if previous_tracking_uri is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = previous_tracking_uri
            mlflow.set_tracking_uri(previous_tracking_uri)


def _train_candidate_body(
    work,
    *,
    target: str,
    tracking_uri: str,
    artifact_dir: Path,
    experiment_name: str,
    registered_name: str,
    include_models: list[str],
    session_id: int,
    fold: int,
    train_size: float,
    positive_class: int,
    n_jobs: int,
    model_path: Path | None,
    comparison_path: Path | None,
    archive_existing_staging: bool,
) -> dict:
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    from pycaret.classification import compare_models, get_config, load_model, pull, save_model, setup

    client = MlflowClient(tracking_uri=tracking_uri)
    _ensure_experiment(client, experiment_name, tracking_uri, artifact_dir)
    mlflow.set_experiment(experiment_name)

    scheme = {
        "train_size": train_size,
        "session_id": session_id,
        "fold": fold,
        "positive_class": positive_class,
        "fold_strategy": "stratifiedkfold",
    }
    dummy = most_frequent_dummy_recall(work, scheme)
    setup(
        data=work,
        target=target,
        session_id=session_id,
        fold=fold,
        fold_strategy="stratifiedkfold",
        train_size=train_size,
        data_split_stratify=True,
        n_jobs=n_jobs,
        log_experiment=True,
        experiment_name=experiment_name,
        html=False,
        verbose=False,
        system_log=False,
        profile=False,
    )
    observed = sorted(int(value) for value in get_config("y").unique())
    if observed[-1] != positive_class:
        raise RuntimeError(
            f"Положительный класс PyCaret {observed[-1]} не равен {positive_class}"
        )
    feature_names = [str(column) for column in get_config("X").columns]
    if "row_id" in feature_names or target in feature_names:
        raise RuntimeError("В признаки кандидата попал row_id или target")

    best = compare_models(include=list(include_models), sort="Recall", n_select=1)
    comparison = pull()
    metrics = _metric_map(comparison)
    if comparison_path is not None:
        comparison_path = Path(comparison_path)
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(comparison_path, index=False)
    # compare_models возвращает оценщик. Для сервиса нужен полный пайплайн PyCaret.
    save_target = Path(model_path) if model_path is not None else artifact_dir / "candidate_model"
    save_target.parent.mkdir(parents=True, exist_ok=True)
    saved = save_model(best, str(save_target), verbose=False)
    saved_path = str(saved[-1] if isinstance(saved, tuple) else saved)
    pipeline = load_model(str(save_target), verbose=False)
    if not hasattr(pipeline, "named_steps") or "trained_model" not in pipeline.named_steps:
        raise RuntimeError("save_model не вернул пайплайн с шагом trained_model")
    decision = staging_decision(metrics["Recall"], dummy["recall_rounded"])
    if mlflow.active_run() is not None:
        mlflow.end_run()
    experiment = client.get_experiment_by_name(experiment_name)
    summary = {
        "admitted": decision["admitted"],
        "stage": decision["stage"],
        "reason": decision["reason"],
        "metrics": metrics,
        "model_recall": metrics["Recall"],
        "dummy_recall": dummy["recall_rounded"],
        "dummy_recall_raw": dummy.get("recall_mean"),
        "selected_model": type(pipeline.named_steps["trained_model"]).__name__,
        "hyperparameters": _json_ready(pipeline.named_steps["trained_model"].get_params()),
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "include_models": list(include_models),
        "session_id": session_id,
        "fold": fold,
        "train_size": train_size,
        "n_jobs": n_jobs,
        "versions": library_versions(),
        "holdout_used": False,
        "production_changed": False,
        "registered": False,
        "registered_name": registered_name,
        "version": None,
        "run_id": None,
        "experiment_id": None if experiment is None else experiment.experiment_id,
        "experiment_name": experiment_name,
        "tracking_uri": tracking_uri,
        "model_path": saved_path,
        "comparison_path": None if comparison_path is None else str(comparison_path),
        "training_rows": int(len(work)),
    }
    with mlflow.start_run(run_name="candidate_gate") as active:
        mlflow.log_param("holdout_used", False)
        mlflow.log_param("positive_class", positive_class)
        mlflow.log_param("selected_model", summary["selected_model"])
        mlflow.log_param("fold", fold)
        mlflow.log_param("session_id", session_id)
        mlflow.log_param("include_models", ",".join(include_models))
        mlflow.log_metric("dummy_recall", dummy["recall_rounded"])
        for name, value in metrics.items():
            mlflow.log_metric(name.replace(".", "_"), value)
        mlflow.log_dict(summary["versions"], "library_versions.json")
        mlflow.log_dict(summary["hyperparameters"], "hyperparameters.json")
        if comparison_path is not None and Path(comparison_path).is_file():
            mlflow.log_artifact(str(comparison_path))
        summary["run_id"] = active.info.run_id
        info = mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=registered_name,
        )
        version = str(info.registered_model_version)
        summary["registered"] = True
        summary["version"] = version
        if decision["admitted"]:
            client.transition_model_version_stage(
                name=registered_name,
                version=version,
                stage="Staging",
                archive_existing_versions=archive_existing_staging,
            )
            mlflow.log_param("gate", "admitted")
        else:
            mlflow.log_param("gate", "rejected")
            summary["stage"] = client.get_model_version(registered_name, version).current_stage
        summary["stage"] = client.get_model_version(registered_name, version).current_stage
        mlflow.set_tag("gate_reason", decision["reason"])
    summary_path = artifact_dir / "candidate_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
