"""Обучение логистической регрессии: признаки, CV, загрузка и стадии Registry."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.split_dataset import model_feature_columns  # noqa: E402
from registry.train_baseline import (  # noqa: E402
    build_logistic_pipeline,
    cross_validated_metrics,
    fit_logistic_regression,
    reference_training_split,
    verify_fitted_model,
)
from mlflow_config import tracking_uri  # noqa: E402
from training.prepare import (  # noqa: E402
    assert_training_source,
    load_training_config,
    prepare_training_frame,
)

LOGISTIC_PATH = ROOT / "models" / "logistic_regression_baseline.pkl"
LIGHTGBM_PATH = ROOT / "models" / "breast_cancer_reference.pkl"


def _frame(rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    signal = np.repeat([0, 1], rows // 2)
    return pd.DataFrame(
        {
            "x1": signal + rng.normal(0, 0.1, rows),
            "x2": rng.normal(size=rows),
            "target": signal,
        }
    )


def test_pipeline_keeps_feature_names_and_lr_settings() -> None:
    model = build_logistic_pipeline(["x1", "x2"], random_state=42)
    estimator = model.named_steps["trained_model"]
    assert model.named_steps["numerical_imputer"].include == ["x1", "x2"]
    assert model.named_steps["categorical_imputer"].include == []
    assert estimator.max_iter == 1000
    assert estimator.random_state == 42
    assert estimator.solver == "lbfgs"


def test_cv_metrics_come_from_folds_on_the_train_split_only() -> None:
    config = {
        "train_size": 0.8,
        "session_id": 42,
        "fold": 5,
        "positive_class": 1,
        "fold_strategy": "stratifiedkfold",
    }
    split = reference_training_split(_frame(), config)
    assert split["train_rows"] + split["internal_test_rows"] == split["reference_rows"]
    assert split["train_rows"] == 64
    evaluated = cross_validated_metrics(split["train"], split["scheme"])
    recall = evaluated["metrics"]["Recall"]
    assert len(recall["folds"]) == 5
    assert recall["mean"] == pytest.approx(float(np.mean(recall["folds"])))
    assert 0.0 <= recall["rounded"] <= 1.0


def test_fitted_model_predicts_and_returns_probabilities() -> None:
    config = load_training_config(ROOT)
    frame = prepare_training_frame(pd.read_csv(ROOT / "data" / "splits" / "reference.csv"))
    split = reference_training_split(frame, config)
    model = fit_logistic_regression(split["train"], split["scheme"])
    sample = split["train"].drop(columns=["target"]).head(5)
    checked = verify_fitted_model(model, sample)
    assert checked["fitted"] is True
    assert len(checked["predictions"]) == 5
    assert len(model.named_steps["numerical_imputer"].include) == 30


def _reference_features() -> pd.DataFrame:
    frame = prepare_training_frame(pd.read_csv(ROOT / "data" / "splits" / "reference.csv"))
    return frame.drop(columns=["target"]).head(5)


def test_saved_artifact_loads_and_predicts() -> None:
    model = joblib.load(LOGISTIC_PATH)
    sample = _reference_features()
    checked = verify_fitted_model(model, sample)
    assert checked["fitted"] is True
    assert len(checked["predictions"]) == 5
    assert len(checked["positive_probability"]) == 5
    assert model.named_steps["trained_model"].__class__.__name__ == "LogisticRegression"


def test_feature_schema_matches_lightgbm() -> None:
    logistic = joblib.load(LOGISTIC_PATH)
    lightgbm = joblib.load(LIGHTGBM_PATH)
    sample = _reference_features()
    expected = model_feature_columns(["row_id", *sample.columns, "target"])
    logistic_features = list(logistic.named_steps["numerical_imputer"].include)
    lightgbm_features = list(lightgbm.named_steps["numerical_imputer"].include)
    assert logistic_features == expected
    assert lightgbm_features == expected
    assert list(logistic.predict(sample))
    assert logistic.predict_proba(sample).shape == (5, 2)
    assert list(lightgbm.predict(sample))
    assert lightgbm.predict_proba(sample).shape == (5, 2)


def test_registry_stages_and_uri_load() -> None:
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    stages = {
        item.version: item.current_stage
        for item in client.search_model_versions("name='breast_cancer_classifier'")
    }
    assert stages.get("2") == "Production"
    assert "Staging" in stages.values()
    assert list(stages.values()).count("Production") == 1
    assert list(stages.values()).count("Staging") == 1
    sample = _reference_features()
    production = mlflow.sklearn.load_model("models:/breast_cancer_classifier/Production")
    staging = mlflow.sklearn.load_model("models:/breast_cancer_classifier/Staging")
    assert production.named_steps["trained_model"].__class__.__name__ == "LogisticRegression"
    assert staging.named_steps["trained_model"].__class__.__name__ == "LGBMClassifier"
    assert list(production.named_steps["numerical_imputer"].include) == list(
        staging.named_steps["numerical_imputer"].include
    )
    checked = verify_fitted_model(production, sample)
    assert len(staging.predict(sample)) == 5
    local = joblib.load(LOGISTIC_PATH)
    assert list(local.predict(sample)) == checked["predictions"]


def test_holdout_is_rejected(tmp_path: Path) -> None:
    holdout = tmp_path / "data" / "splits" / "holdout.csv"
    holdout.parent.mkdir(parents=True)
    holdout.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="holdout"):
        assert_training_source(holdout, tmp_path)
