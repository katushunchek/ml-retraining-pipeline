"""Регистрация уже сохранённой модели в серверном Model Registry.

Обучение и compare_models не вызываются. mlruns/ только читается.
"""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn.pipeline
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mlflow_config import tracking_uri  # noqa: E402
from registry.gate import find_dummy_recall, select_best_run, staging_decision  # noqa: E402
from training.prepare import assert_training_source, prepare_training_frame  # noqa: E402

FILE_STORE = (ROOT / "mlruns").resolve().as_uri()
EXPERIMENT_NAME = "breast_cancer_registry"
REGISTERED_NAME = "breast_cancer_classifier"
SOURCE_EXPERIMENT = "breast_cancer_reference"
MODEL_PATH = ROOT / "models" / "breast_cancer_reference.pkl"
PREDICT_ROWS = 5


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mlruns_manifest() -> str:
    lines = []
    for path in sorted(item for item in (ROOT / "mlruns").rglob("*") if item.is_file()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.stat().st_size}  {path.relative_to(ROOT).as_posix()}")
    return "\n".join(lines) + "\n"


def _source_runs() -> list[dict]:
    client = MlflowClient(tracking_uri=FILE_STORE)
    experiment = client.get_experiment_by_name(SOURCE_EXPERIMENT)
    if experiment is None:
        raise RuntimeError("Файловый эксперимент breast_cancer_reference не найден")
    stored = client.search_runs([experiment.experiment_id], max_results=50)
    runs = []
    for run in stored:
        runs.append(
            {
                "run_id": run.info.run_id,
                "run_name": run.data.tags.get("mlflow.runName"),
                "recall": run.data.metrics.get("Recall"),
                "metrics": dict(run.data.metrics),
                "params": dict(run.data.params),
                "experiment_id": experiment.experiment_id,
            }
        )
    return runs


def _prediction_frame() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    source = assert_training_source(ROOT / "data" / "splits" / "reference.csv", ROOT)
    frame = pd.read_csv(source)
    prepared = prepare_training_frame(frame)
    sample = prepared.head(PREDICT_ROWS)
    features = sample.drop(columns=["target"])
    return frame.head(PREDICT_ROWS), features, int(len(frame))


def register() -> dict:
    before_manifest = _mlruns_manifest()
    before_model = _sha256(MODEL_PATH)
    runs = _source_runs()
    best = select_best_run(runs)
    decision = staging_decision(best["recall"], find_dummy_recall(runs))

    from pycaret.classification import load_model

    loaded = load_model(str(MODEL_PATH.with_suffix("")), verbose=False)
    if not isinstance(loaded, sklearn.pipeline.Pipeline):
        raise TypeError(
            "Сохранённый объект не является sklearn Pipeline: "
            f"{type(loaded).__module__}.{type(loaded).__name__}"
        )
    identity, features, dataset_rows = _prediction_frame()
    local_pred = [int(value) for value in loaded.predict(features)]
    local_proba = [float(value) for value in loaded.predict_proba(features)[:, 1]]

    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="register_breast_cancer_reference") as run:
        mlflow.log_param("source_experiment_name", SOURCE_EXPERIMENT)
        mlflow.log_param("source_experiment_id", best["experiment_id"])
        mlflow.log_param("source_run_id", best["run_id"])
        mlflow.log_param("source_run_name", best["run_name"])
        mlflow.log_param("seed", 42)
        mlflow.log_param("dataset_path", "data/splits/reference.csv")
        mlflow.log_param("dataset_rows", dataset_rows)
        mlflow.log_param("feature_count", 30)
        mlflow.log_param("positive_class", 1)
        mlflow.log_param("positive_label", "malignant")
        mlflow.log_param("holdout_used", False)
        mlflow.log_param("local_model_path", "models/breast_cancer_reference.pkl")
        mlflow.log_param("mlflow_flavor", "sklearn")
        for name, value in sorted(best["params"].items()):
            mlflow.log_param(f"model_{name}", value)
        for name, value in sorted(best["metrics"].items()):
            mlflow.log_metric(name, float(value))
        signature = infer_signature(features, loaded.predict(features))
        info = mlflow.sklearn.log_model(
            loaded,
            artifact_path="model",
            signature=signature,
            input_example=features,
            registered_model_name=REGISTERED_NAME,
        )
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="pycaret_model")
        server_run_id = run.info.run_id

    version = str(info.registered_model_version)
    if decision["admitted"]:
        client.transition_model_version_stage(
            name=REGISTERED_NAME,
            version=version,
            stage=decision["stage"],
        )
    registered = client.get_registered_model(REGISTERED_NAME)
    model_version = client.get_model_version(REGISTERED_NAME, version)
    artifacts = client.list_artifacts(server_run_id)
    restored = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}/{version}")
    restored_pred = [int(value) for value in restored.predict(features)]
    if restored_pred != local_pred:
        raise RuntimeError(
            "predict() модели из Registry не совпал с локальной моделью: "
            f"{restored_pred} и {local_pred}"
        )

    after_manifest = _mlruns_manifest()
    after_model = _sha256(MODEL_PATH)
    if after_manifest != before_manifest:
        raise RuntimeError("Каталог mlruns/ изменился во время регистрации")
    if after_model != before_model:
        raise RuntimeError("Файл models/breast_cancer_reference.pkl изменился")

    summary = {
        "tracking_uri": uri,
        "source_experiment_name": SOURCE_EXPERIMENT,
        "source_experiment_id": best["experiment_id"],
        "source_run_id": best["run_id"],
        "source_run_name": best["run_name"],
        "source_metrics": {key: float(value) for key, value in best["metrics"].items()},
        "source_params": best["params"],
        "server_experiment_name": EXPERIMENT_NAME,
        "server_experiment_id": experiment.experiment_id,
        "server_run_id": server_run_id,
        "registered_name": REGISTERED_NAME,
        "version": version,
        "stage": model_version.current_stage,
        "stage_decision": decision,
        "registry_versions": [item.version for item in registered.latest_versions],
        "artifact_path": info.artifact_path,
        "model_uri": f"models:/{REGISTERED_NAME}/{version}",
        "flavors": ["sklearn", "python_function"],
        "artifact_names": [item.path for item in artifacts],
        "local_model_type": f"{type(loaded).__module__}.{type(loaded).__name__}",
        "sklearn_pipeline": True,
        "local_predict": local_pred,
        "registry_predict": restored_pred,
        "positive_class_probability": local_proba,
        "prediction_row_ids": [int(value) for value in identity["row_id"].tolist()],
        "holdout_used": False,
        "retrained": False,
        "mlruns_unchanged": True,
        "model_file_unchanged": True,
        "model_sha256": after_model,
    }
    report_dir = ROOT / "reports" / "registry"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "registration_report.json"
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    try:
        summary = register()
    except Exception:
        report_dir = ROOT / "reports" / "registry"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "register_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    error_path = ROOT / "reports" / "registry" / "register_error.txt"
    if error_path.exists():
        error_path.unlink()
    print(f"source_run_id={summary['source_run_id']}")
    print(f"server_run_id={summary['server_run_id']}")
    print(f"version={summary['version']}")
    print(f"stage={summary['stage']}")
    print(f"registry_predict={summary['registry_predict']}")


if __name__ == "__main__":
    main()
