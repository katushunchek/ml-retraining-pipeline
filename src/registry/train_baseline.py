"""Обученная логистическая регрессия для начальной Production-модели.

Метрики считаются той же кросс-валидацией, что и у LightGBM.
Holdout не читается. LightGBM не изменяется.
"""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pycaret.internal.preprocess.transformers import CleanColumnNames, TransformerWrapper
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from registry.baseline import cv_scheme  # noqa: E402
from mlflow_config import tracking_uri  # noqa: E402
from training.prepare import (  # noqa: E402
    TARGET_COLUMN,
    assert_training_source,
    load_training_config,
    prepare_training_frame,
)

REGISTERED_NAME = "breast_cancer_classifier"
LIGHTGBM_VERSION = "1"
MODEL_PATH = ROOT / "models" / "logistic_regression_baseline.pkl"
LIGHTGBM_PATH = ROOT / "models" / "breast_cancer_reference.pkl"
PREDICT_ROWS = 5


def logistic_estimator(random_state: int) -> LogisticRegression:
    """Параметры sklearn-оценки PyCaret для id lr, без подбора гиперпараметров."""
    return LogisticRegression(
        C=1.0,
        class_weight=None,
        dual=False,
        fit_intercept=True,
        intercept_scaling=1,
        max_iter=1000,
        penalty="l2",
        random_state=random_state,
        solver="lbfgs",
        tol=0.0001,
        warm_start=False,
    )


def build_logistic_pipeline(feature_names: list[str], random_state: int) -> Pipeline:
    """Та же предобработка, что у сохранённого пайплайна: mean, пустой categorical, clean names."""
    if len(feature_names) < 1:
        raise ValueError("Список признаков пуст")
    return Pipeline(
        steps=[
            (
                "numerical_imputer",
                TransformerWrapper(
                    transformer=SimpleImputer(strategy="mean"),
                    include=list(feature_names),
                ),
            ),
            (
                "categorical_imputer",
                TransformerWrapper(
                    transformer=SimpleImputer(strategy="most_frequent"),
                    include=[],
                ),
            ),
            (
                "clean_column_names",
                TransformerWrapper(
                    transformer=CleanColumnNames(match=r"[\]\[\,\{\}\"\:]+"),
                ),
            ),
            ("trained_model", logistic_estimator(random_state)),
        ]
    )


def _binary_auc(y_true, y_score) -> float:
    if getattr(y_score, "ndim", 1) == 2:
        y_score = y_score[:, 1]
    return float(roc_auc_score(y_true, y_score))


def _scorers(positive_label: int) -> dict:
    return {
        "Accuracy": make_scorer(accuracy_score),
        "AUC": make_scorer(_binary_auc, response_method="predict_proba"),
        "Recall": make_scorer(recall_score, pos_label=positive_label, zero_division=0),
        "Precision": make_scorer(precision_score, pos_label=positive_label, zero_division=0),
        "F1": make_scorer(f1_score, pos_label=positive_label, zero_division=0),
        "Kappa": make_scorer(cohen_kappa_score),
        "MCC": make_scorer(matthews_corrcoef),
    }


def reference_training_split(frame: pd.DataFrame, config: dict) -> dict:
    """Внутреннее разбиение PyCaret. В обучение попадает только train, не хвост 20%."""
    scheme = cv_scheme(config)
    train, internal_test = train_test_split(
        frame,
        train_size=scheme["train_size"],
        stratify=frame[TARGET_COLUMN],
        random_state=scheme["session_id"],
        shuffle=scheme["data_split_shuffle"],
    )
    return {
        "scheme": scheme,
        "train": train.reset_index(drop=True),
        "reference_rows": int(len(frame)),
        "train_rows": int(len(train)),
        "internal_test_rows": int(len(internal_test)),
    }


def cross_validated_metrics(train: pd.DataFrame, scheme: dict) -> dict:
    features = [column for column in train.columns if column != TARGET_COLUMN]
    labels = train[TARGET_COLUMN].astype(int)
    cv = StratifiedKFold(n_splits=scheme["fold"], shuffle=scheme["fold_shuffle"])
    pipeline = build_logistic_pipeline(features, scheme["session_id"])
    scores = cross_validate(
        pipeline,
        train.loc[:, features],
        labels,
        cv=cv,
        scoring=_scorers(scheme["positive_label"]),
        n_jobs=1,
    )
    metrics = {}
    for name in ("Accuracy", "AUC", "Recall", "Precision", "F1", "Kappa", "MCC"):
        folds = [float(value) for value in scores[f"test_{name}"]]
        mean = float(np.mean(folds))
        metrics[name] = {
            "folds": folds,
            "mean": mean,
            "rounded": float(np.round(mean, scheme["display_decimals"])),
        }
    return {"feature_names": features, "metrics": metrics}


def fit_logistic_regression(train: pd.DataFrame, scheme: dict) -> Pipeline:
    features = [column for column in train.columns if column != TARGET_COLUMN]
    model = build_logistic_pipeline(features, scheme["session_id"])
    model.fit(train.loc[:, features], train[TARGET_COLUMN].astype(int))
    return model


def verify_fitted_model(model: Pipeline, features: pd.DataFrame) -> dict:
    estimator = model.named_steps["trained_model"]
    check_is_fitted(estimator)
    if list(estimator.classes_) != [0, 1]:
        raise RuntimeError(f"Классы модели {list(estimator.classes_)}, ожидались [0, 1]")
    include = list(model.named_steps["numerical_imputer"].include)
    if include != list(features.columns):
        raise RuntimeError("Пайплайн обучен на другом списке признаков")
    predicted = [int(value) for value in model.predict(features)]
    proba = np.asarray(model.predict_proba(features), dtype=float)
    if proba.shape != (len(features), 2):
        raise RuntimeError(f"Неожиданная форма predict_proba: {proba.shape}")
    if not np.allclose(proba.sum(axis=1), 1.0):
        raise RuntimeError("Строки predict_proba не суммируются в 1")
    if any(value not in (0, 1) for value in predicted):
        raise RuntimeError(f"predict вернул метки вне {{0, 1}}: {predicted}")
    return {
        "predictions": predicted,
        "positive_probability": [float(value) for value in proba[:, 1]],
        "fitted": True,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mlruns_manifest() -> str:
    lines = []
    for path in sorted(item for item in (ROOT / "mlruns").rglob("*") if item.is_file()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.stat().st_size}  {path.relative_to(ROOT).as_posix()}")
    return "\n".join(lines) + "\n"


def train_and_register() -> dict:
    config = load_training_config(ROOT)
    source = assert_training_source(ROOT / config["reference_path"], ROOT)
    prepared = prepare_training_frame(pd.read_csv(source))
    if prepared.shape[1] != 31:
        raise RuntimeError("Ожидались 30 признаков и target")
    split = reference_training_split(prepared, config)
    evaluated = cross_validated_metrics(split["train"], split["scheme"])
    recall = evaluated["metrics"]["Recall"]["rounded"]
    if not np.isfinite(recall):
        raise RuntimeError("Recall кросс-валидации не посчитан")
    model = fit_logistic_regression(split["train"], split["scheme"])
    sample = split["train"].drop(columns=[TARGET_COLUMN]).head(PREDICT_ROWS)
    local_check = verify_fitted_model(model, sample)
    n_iter = [int(value) for value in np.ravel(model.named_steps["trained_model"].n_iter_)]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    reloaded_check = verify_fitted_model(reloaded, sample)
    if reloaded_check["predictions"] != local_check["predictions"]:
        raise RuntimeError("Сохранённый артефакт предсказывает иначе, чем модель в памяти")

    before_manifest = _mlruns_manifest()
    lightgbm_hash = _sha256(LIGHTGBM_PATH)
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    versions_before = client.search_model_versions(f"name='{REGISTERED_NAME}'")
    version_numbers = [item.version for item in versions_before]
    if version_numbers != [LIGHTGBM_VERSION]:
        raise RuntimeError(f"Перед регистрацией ожидалась только версия 1, найдено {version_numbers}")
    stage_before = client.get_model_version(REGISTERED_NAME, LIGHTGBM_VERSION).current_stage
    if stage_before != "Staging":
        raise RuntimeError(f"Версия 1 находится в стадии {stage_before}, ожидалась Staging")

    mlflow.set_experiment("breast_cancer_registry")
    with mlflow.start_run(run_name="logistic_regression_baseline"):
        mlflow.log_param("algorithm", "LogisticRegression")
        mlflow.log_param("dataset_path", "data/splits/reference.csv")
        mlflow.log_param("train_rows", split["train_rows"])
        mlflow.log_param("internal_test_rows_not_used", split["internal_test_rows"])
        mlflow.log_param("holdout_used", False)
        mlflow.log_param("session_id", split["scheme"]["session_id"])
        mlflow.log_param("fold", split["scheme"]["fold"])
        mlflow.log_param("positive_label", split["scheme"]["positive_label"])
        for name, payload in evaluated["metrics"].items():
            mlflow.log_metric(name, payload["mean"])
        signature = infer_signature(sample, reloaded.predict(sample))
        info = mlflow.sklearn.log_model(
            reloaded,
            artifact_path="model",
            signature=signature,
            input_example=sample,
            registered_model_name=REGISTERED_NAME,
        )
        server_run_id = mlflow.active_run().info.run_id

    version = str(info.registered_model_version)
    registered_uri = f"models:/{REGISTERED_NAME}/{version}"
    registered = mlflow.sklearn.load_model(registered_uri)
    registered_check = verify_fitted_model(registered, sample)
    if registered_check["predictions"] != local_check["predictions"]:
        raise RuntimeError("Модель из Registry предсказывает иначе, чем локальный артефакт")

    client.transition_model_version_stage(
        name=REGISTERED_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=False,
    )
    production = client.get_model_version(REGISTERED_NAME, version)
    staging = client.get_model_version(REGISTERED_NAME, LIGHTGBM_VERSION)
    if production.current_stage != "Production":
        raise RuntimeError(f"Новая версия получила стадию {production.current_stage}")
    if staging.current_stage != "Staging":
        raise RuntimeError(f"Версия 1 сменила стадию на {staging.current_stage}")

    production_model = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}/Production")
    staging_model = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}/Staging")
    production_check = verify_fitted_model(production_model, sample)
    staging_prediction = [int(value) for value in staging_model.predict(sample)]
    if type(production_model.named_steps["trained_model"]).__name__ != "LogisticRegression":
        raise RuntimeError("URI Production загрузил не логистическую регрессию")
    if type(staging_model.named_steps["trained_model"]).__name__ != "LGBMClassifier":
        raise RuntimeError("URI Staging загрузил не LightGBM")
    if _sha256(LIGHTGBM_PATH) != lightgbm_hash or _mlruns_manifest() != before_manifest:
        raise RuntimeError("Изменились LightGBM или файловое хранилище mlruns")

    report = {
        "algorithm": "LogisticRegression",
        "hyperparameters": logistic_estimator(split["scheme"]["session_id"]).get_params(),
        "preprocessing": [
            "SimpleImputer(strategy=mean) на 30 признаках",
            "SimpleImputer(strategy=most_frequent) с пустым списком категориальных столбцов",
            "CleanColumnNames",
        ],
        "feature_count": len(evaluated["feature_names"]),
        "feature_names": evaluated["feature_names"],
        "scheme": split["scheme"],
        "reference_rows": split["reference_rows"],
        "train_rows": split["train_rows"],
        "internal_test_rows": split["internal_test_rows"],
        "internal_test_used_for_fit": False,
        "internal_test_scored": False,
        "holdout_used": False,
        "lightgbm_retrained": False,
        "metrics": evaluated["metrics"],
        "estimator_n_iter": n_iter,
        "previous_pycaret_recall_not_used": 0.8974,
        "local_predict": local_check,
        "registered_predict": registered_check,
        "production_predict": production_check,
        "staging_predict": staging_prediction,
        "local_model_path": "models/logistic_regression_baseline.pkl",
        "tracking_uri": uri,
        "server_run_id": server_run_id,
        "registered_name": REGISTERED_NAME,
        "version": version,
        "model_uri": registered_uri,
        "production_stage": production.current_stage,
        "staging_version": LIGHTGBM_VERSION,
        "staging_stage": staging.current_stage,
        "lightgbm_sha256_unchanged": True,
        "mlruns_unchanged": True,
    }
    report_path = ROOT / "reports" / "registry" / "production_baseline.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    try:
        report = train_and_register()
    except Exception:
        path = ROOT / "reports" / "registry" / "production_baseline_error.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    error_path = ROOT / "reports" / "registry" / "production_baseline_error.txt"
    if error_path.exists():
        error_path.unlink()
    recall = report["metrics"]["Recall"]["rounded"]
    print(f"recall={recall}")
    print(f"version={report['version']}")
    print(f"production_stage={report['production_stage']}")
    print(f"staging_stage={report['staging_stage']}")


if __name__ == "__main__":
    main()
