"""Flask A/B: модель A из Production, модель B из Staging."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from flask import Flask, jsonify, request
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mlflow_config import tracking_uri as configured_tracking_uri  # noqa: E402
from serving.logger import RequestLogger  # noqa: E402
from serving.router import assignment_for, bucket_for, read_model_b_share  # noqa: E402

REGISTERED_NAME = "breast_cancer_classifier"
EXPECTED = {
    "A": {"stage": "Production", "version": "2", "estimator": "LogisticRegression"},
    "B": {"stage": "Staging", "version": "1", "estimator": "LGBMClassifier"},
}


def _load_stage(client: MlflowClient, stage: str) -> dict | None:
    versions = client.get_latest_versions(REGISTERED_NAME, stages=[stage])
    if not versions:
        return None
    if len(versions) != 1:
        raise RuntimeError(f"В стадии {stage} ожидалась одна версия, найдено {len(versions)}")
    current = versions[0]
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}/{stage}")
    estimator_name = type(model.named_steps["trained_model"]).__name__
    names = list(model.named_steps["numerical_imputer"].include)
    if len(names) != 30:
        raise RuntimeError(f"У модели стадии {stage} {len(names)} признаков, ожидалось 30")
    return {
        "model": model,
        "version": str(current.version),
        "stage": stage,
        "estimator": estimator_name,
        "feature_names": names,
    }


def load_registry_models(tracking_uri: str) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    production = _load_stage(client, "Production")
    if production is None:
        raise RuntimeError("В Registry нет модели стадии Production")
    staging = _load_stage(client, "Staging")
    loaded = {"A": {key: production[key] for key in ("model", "version", "stage", "estimator")}}
    feature_names = production["feature_names"]
    if staging is not None:
        if staging["feature_names"] != feature_names:
            raise RuntimeError("Схемы признаков Production и Staging различаются")
        loaded["B"] = {key: staging[key] for key in ("model", "version", "stage", "estimator")}
    return {
        "models": loaded,
        "feature_names": feature_names,
        "staging_available": staging is not None,
        "fingerprint": (
            loaded["A"]["version"],
            None if staging is None else loaded["B"]["version"],
        ),
    }


class RegistryReloader:
    def __init__(self, tracking_uri: str):
        self.tracking_uri = tracking_uri
        self.fingerprint = None
        self.payload = None

    def refresh(self, force: bool = False) -> dict:
        mlflow.set_tracking_uri(self.tracking_uri)
        client = MlflowClient(tracking_uri=self.tracking_uri)
        production = client.get_latest_versions(REGISTERED_NAME, stages=["Production"])
        staging = client.get_latest_versions(REGISTERED_NAME, stages=["Staging"])
        fingerprint = (
            None if not production else str(production[0].version),
            None if not staging else str(staging[0].version),
        )
        if force or self.payload is None or fingerprint != self.fingerprint:
            self.payload = load_registry_models(self.tracking_uri)
            self.fingerprint = fingerprint
        return self.payload


def _features_frame(payload: dict, feature_names: list[str]) -> pd.DataFrame:
    raw = payload.get("features")
    if not isinstance(raw, dict):
        raise ValueError("Поле features должно быть объектом с 30 признаками")
    missing = [name for name in feature_names if name not in raw]
    if missing:
        raise ValueError("Не хватает признаков: " + ", ".join(missing))
    unknown = sorted(set(raw) - set(feature_names))
    if unknown:
        raise ValueError("Лишние поля признаков: " + ", ".join(unknown))
    row = {}
    for name in feature_names:
        try:
            value = float(raw[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Признак {name} должен быть числом") from exc
        if not math.isfinite(value):
            raise ValueError(f"Признак {name} должен быть конечным числом")
        row[name] = value
    return pd.DataFrame([row], columns=feature_names)


def _positive_probability(model, frame: pd.DataFrame) -> float:
    estimator = model.named_steps["trained_model"]
    proba = model.predict_proba(frame)
    class_index = list(estimator.classes_).index(1)
    return float(proba[0, class_index])


def create_app(
    *,
    models: dict | None = None,
    feature_names: list[str] | None = None,
    traffic_path: Path | None = None,
    db_path: Path | None = None,
    tracking_uri: str | None = None,
) -> Flask:
    reloader = None
    if models is None:
        tracking_uri = tracking_uri or configured_tracking_uri()
        reloader = RegistryReloader(tracking_uri)
        registry = reloader.refresh(force=True)
        models = registry["models"]
        feature_names = registry["feature_names"]
    if feature_names is None or len(feature_names) != 30:
        raise RuntimeError("Схема признаков не задана или содержит не 30 столбцов")

    application = Flask(__name__)
    application.config["MODELS"] = models
    application.config["FEATURE_NAMES"] = list(feature_names)
    application.config["TRAFFIC_PATH"] = Path(traffic_path or ROOT / "configs" / "traffic.yaml")
    application.config["REQUEST_LOG"] = RequestLogger(Path(db_path or ROOT / "logs" / "requests.db"))
    application.config["RELOADER"] = reloader

    def current_models() -> dict:
        if application.config["RELOADER"] is not None:
            payload = application.config["RELOADER"].refresh()
            application.config["MODELS"] = payload["models"]
            application.config["FEATURE_NAMES"] = payload["feature_names"]
        return application.config["MODELS"]

    @application.get("/health")
    def health():
        loaded = current_models()
        staging = loaded.get("B")
        return jsonify(
            {
                "status": "ok",
                "production_version": loaded["A"]["version"],
                "staging_version": None if staging is None else staging["version"],
                "staging_available": staging is not None,
                "production_estimator": loaded["A"]["estimator"],
                "staging_estimator": None if staging is None else staging["estimator"],
            }
        )

    @application.post("/reload")
    def reload_models():
        if application.config["RELOADER"] is None:
            return jsonify({"reloaded": False, "reason": "Модели заданы локально, Registry не используется"})
        payload = application.config["RELOADER"].refresh(force=True)
        application.config["MODELS"] = payload["models"]
        return jsonify(
            {
                "reloaded": True,
                "production_version": payload["models"]["A"]["version"],
                "staging_version": None
                if "B" not in payload["models"]
                else payload["models"]["B"]["version"],
            }
        )

    @application.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Ожидался JSON-объект"}), 400
        request_id = payload.get("request_id")
        request_kind = payload.get("request_kind") or "unspecified"
        try:
            share = read_model_b_share(application.config["TRAFFIC_PATH"])
            slot = assignment_for(request_id, share)
            frame = _features_frame(payload, application.config["FEATURE_NAMES"])
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        loaded = current_models()
        fallback = False
        if slot == "B" and "B" not in loaded:
            slot = "A"
            fallback = True
        selected = loaded[slot]
        prediction = int(selected["model"].predict(frame)[0])
        probability = _positive_probability(selected["model"], frame)
        features = {name: float(frame.iloc[0][name]) for name in frame.columns}
        application.config["REQUEST_LOG"].write(
            {
                "request_id": request_id,
                "features": features,
                "model_name": REGISTERED_NAME,
                "model_version": selected["version"],
                "stage": selected["stage"],
                "prediction": prediction,
                "probability": probability,
                "model_slot": slot,
                "request_kind": request_kind,
            }
        )
        return jsonify(
            {
                "request_id": request_id,
                "model": slot,
                "model_name": REGISTERED_NAME,
                "model_version": selected["version"],
                "stage": selected["stage"],
                "prediction": prediction,
                "probability": probability,
                "bucket": bucket_for(request_id),
                "staging_fallback": fallback,
                "request_kind": request_kind,
            }
        )

    return application


def main() -> None:
    application = create_app()
    application.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_PORT", "8000")),
    )


if __name__ == "__main__":
    main()
