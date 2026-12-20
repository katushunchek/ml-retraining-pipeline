"""Роутер, журнал и контракт Flask без holdout и без смены Registry."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlflow_config import tracking_uri  # noqa: E402
from serving.app import EXPECTED, REGISTERED_NAME, create_app, load_registry_models  # noqa: E402
from serving.logger import RequestLogger  # noqa: E402
from serving.router import assignment_for, bucket_for, read_model_b_share  # noqa: E402


FEATURES = [f"f{i}" for i in range(30)]


class FakeModel:
    def __init__(self, name: str, prediction: int):
        self.estimator = type(name, (), {"classes_": [0, 1]})()
        self.estimator_name = name
        self.prediction = prediction
        self.named_steps = {
            "numerical_imputer": SimpleNamespace(include=list(FEATURES)),
            "trained_model": self.estimator,
        }
        self.calls = 0

    def predict(self, frame: pd.DataFrame):
        self.calls += 1
        assert list(frame.columns) == FEATURES
        return np.array([self.prediction])

    def predict_proba(self, frame: pd.DataFrame):
        value = 0.25 if self.prediction == 0 else 0.75
        return np.array([[1.0 - value, value]])


def test_bucket_uses_first_eight_hex_digits() -> None:
    import hashlib

    digest = hashlib.sha256(b"request-7").hexdigest()
    assert bucket_for("request-7") == int(digest[:8], 16) % 100


def test_same_request_id_keeps_the_same_model() -> None:
    first = assignment_for("stable-id", 0.5)
    assert assignment_for("stable-id", 0.5) == first


def test_share_edges_and_file_override(tmp_path: Path) -> None:
    assert assignment_for("any", 0.0) == "A"
    assert assignment_for("any", 1.0) == "B"
    path = tmp_path / "traffic.yaml"
    path.write_text("model_b_share: 0.5\n", encoding="utf-8")
    assert read_model_b_share(path, {}) == 0.5
    path.write_text("model_b_share: 0.3\n", encoding="utf-8")
    assert read_model_b_share(path, {}) == 0.3
    assert read_model_b_share(path, {"AB_MODEL_B_SHARE": "0.1"}) == 0.1


def test_logger_stores_features_version_stage_and_answer(tmp_path: Path) -> None:
    logger = RequestLogger(tmp_path / "requests.db")
    features = {name: float(index) for index, name in enumerate(FEATURES)}
    logger.write(
        {
            "request_id": "row-1",
            "features": features,
            "model_name": REGISTERED_NAME,
            "model_version": "2",
            "stage": "Production",
            "prediction": 1,
            "probability": 0.8,
        }
    )
    stored = logger.rows()
    assert stored[0]["request_id"] == "row-1"
    assert stored[0]["features"] == features
    assert stored[0]["model_version"] == "2"
    assert stored[0]["stage"] == "Production"
    assert stored[0]["prediction"] == 1
    assert stored[0]["probability"] == 0.8
    assert stored[0]["request_kind"] == "unspecified"


def _client(tmp_path: Path):
    production = FakeModel("LogisticRegression", 0)
    staging = FakeModel("LGBMClassifier", 1)
    application = create_app(
        models={
            "A": {"model": production, "version": "2", "stage": "Production", "estimator": "LogisticRegression"},
            "B": {"model": staging, "version": "1", "stage": "Staging", "estimator": "LGBMClassifier"},
        },
        feature_names=FEATURES,
        traffic_path=tmp_path / "traffic.yaml",
        db_path=tmp_path / "requests.db",
    )
    (tmp_path / "traffic.yaml").write_text("model_b_share: 1.0\n", encoding="utf-8")
    return application.test_client(), production, staging


def test_predict_assigns_logs_and_rejects_bad_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AB_MODEL_B_SHARE", raising=False)
    client, production, staging = _client(tmp_path)
    payload = {"request_id": "req-b", "features": {name: 0.1 for name in FEATURES}}
    first = client.post("/predict", json=payload)
    second = client.post("/predict", json=payload)
    assert first.status_code == 200
    body = first.get_json()
    assert body["model"] == "B"
    assert body["model_version"] == "1"
    assert body["stage"] == "Staging"
    assert body["prediction"] == 1
    assert second.get_json()["model"] == body["model"]
    assert production.calls == 0
    assert staging.calls == 2
    assert client.post("/predict", json={"features": {}}).status_code == 400
    health = client.get("/health")
    assert health.get_json()["production_version"] == "2"
    assert health.get_json()["staging_version"] == "1"


def test_predict_rejects_non_finite_and_non_numeric(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AB_MODEL_B_SHARE", raising=False)
    client, _, _ = _client(tmp_path)
    payload = {"request_id": "bad", "features": {name: 0.1 for name in FEATURES}}
    payload["features"]["f0"] = "abc"
    assert client.post("/predict", json=payload).status_code == 400
    payload["features"]["f0"] = float("inf")
    assert client.post("/predict", json=payload).status_code == 400
    payload["features"]["f0"] = float("nan")
    assert client.post("/predict", json=payload).status_code == 400
    extra = {"request_id": "bad", "features": {name: 0.1 for name in FEATURES}}
    extra["features"]["extra"] = 1.0
    assert client.post("/predict", json=extra).status_code == 400


def test_registry_models_match_expected_versions() -> None:
    loaded = load_registry_models(tracking_uri())
    assert loaded["models"]["A"]["stage"] == "Production"
    assert loaded["models"]["A"]["version"]
    assert loaded["feature_names"] == list(loaded["models"]["A"]["model"].named_steps["numerical_imputer"].include)
    assert len(loaded["feature_names"]) == 30
    if loaded["staging_available"]:
        assert loaded["models"]["B"]["stage"] == "Staging"
        assert loaded["models"]["B"]["version"]


def test_missing_staging_routes_to_production(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AB_MODEL_B_SHARE", raising=False)
    production = FakeModel("LogisticRegression", 0)
    application = create_app(
        models={
            "A": {"model": production, "version": "2", "stage": "Production", "estimator": "LogisticRegression"},
        },
        feature_names=FEATURES,
        traffic_path=tmp_path / "traffic.yaml",
        db_path=tmp_path / "requests.db",
    )
    (tmp_path / "traffic.yaml").write_text("model_b_share: 1.0\n", encoding="utf-8")
    client = application.test_client()
    payload = {"request_id": "missing-b", "features": {name: 0.1 for name in FEATURES}, "request_kind": "smoke"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.get_json()
    assert body["model"] == "A"
    assert body["staging_fallback"] is True
    health = client.get("/health").get_json()
    assert health["staging_available"] is False
    assert health["staging_version"] is None
