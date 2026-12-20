"""Точка входа переобучения.

По умолчанию рабочий Registry закрыт. DAG передаёт --allow-registry и HTTP URI.
Обучение при дрифте идёт на размеченной текущей партии, holdout не читается.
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

from drift.check import compare_frames, load_monitoring_frame  # noqa: E402
from pipeline.decisions import assert_training_frame_allowed  # noqa: E402
from training.candidate import train_candidate  # noqa: E402
from training.prepare import load_training_config, prepare_training_frame  # noqa: E402

PRODUCTION_URIS = {
    "http://127.0.0.1:5001",
    "http://mlflow:5000",
}


def assert_isolated_uri(tracking_uri: str) -> str:
    uri = tracking_uri.strip()
    if uri in PRODUCTION_URIS or uri.rstrip("/") in PRODUCTION_URIS:
        raise RuntimeError("Рабочий MLflow Registry для автоматической регистрации закрыт")
    if "mlflow/mlflow.db" in uri.replace("\\", "/"):
        raise RuntimeError("Нельзя регистрировать кандидата в рабочий файл mlflow/mlflow.db")
    if not uri.startswith("sqlite:///"):
        raise RuntimeError("Изолированное обучение принимает только sqlite:/// URI")
    return uri


def assert_training_uri(tracking_uri: str, allow_registry: bool) -> str:
    uri = tracking_uri.strip()
    if not allow_registry:
        return assert_isolated_uri(uri)
    if "mlflow/mlflow.db" in uri.replace("\\", "/") and not uri.startswith("http"):
        raise RuntimeError("Прямая запись в файл mlflow/mlflow.db запрещена, нужен HTTP URI сервера")
    if not (uri.startswith("http://") or uri.startswith("https://") or uri.startswith("sqlite:///")):
        raise RuntimeError("Tracking URI должен быть HTTP сервера или sqlite изолированного прогона")
    return uri


def select_training_frame(reference_path: Path, current_path: Path):
    """При дрифте учимся на размеченной current, иначе этот вход не вызывается."""
    assert_training_frame_allowed(current_path)
    current = load_monitoring_frame(current_path)
    if "target" not in current.columns:
        raise RuntimeError("В current нет меток, переобучение на неразмеченной партии запрещено")
    if current["target"].isna().any():
        raise RuntimeError("В current есть пустые метки")
    prepared = prepare_training_frame(current)
    return prepared, {
        "training_source": str(current_path),
        "training_rows": int(len(prepared)),
        "reference_rows": int(len(load_monitoring_frame(reference_path))),
        "used_current_labels": True,
        "combined_with_reference": False,
        "reason": (
            "Текущая партия содержит те же row_id, что и reference, со сдвигом признаков. "
            "Объединение продублировало бы наблюдения, поэтому обучение идёт на размеченной current."
        ),
    }


def run_entry(
    reference_path: Path,
    current_path: Path,
    tracking_uri: str,
    artifact_dir: Path,
    allow_registry: bool = False,
) -> dict:
    reference = load_monitoring_frame(reference_path)
    current = load_monitoring_frame(current_path)
    drift = compare_frames(reference, current)
    if not drift["retrain"]:
        return {
            "training_executed": False,
            "status": drift["status"],
            "psi_max": drift["psi_max"],
            "branch": "skip_retraining",
        }
    uri = assert_training_uri(tracking_uri, allow_registry=allow_registry)
    config = load_training_config(ROOT)
    prepared, source_info = select_training_frame(reference_path, current_path)
    artifact_dir = Path(artifact_dir)
    summary = train_candidate(
        prepared,
        target="target",
        tracking_uri=uri,
        artifact_dir=artifact_dir,
        experiment_name="breast_cancer_retrain",
        registered_name="breast_cancer_classifier",
        include_models=list(config["include_models"]),
        session_id=int(config["session_id"]),
        fold=int(config["fold"]),
        train_size=float(config["train_size"]),
        positive_class=int(config["positive_class"]),
        n_jobs=int(config["n_jobs"]),
        model_path=ROOT / "models" / "breast_cancer_candidate",
        comparison_path=ROOT / "reports" / "retrain" / "model_comparison.csv",
        archive_existing_staging=True,
    )
    summary["training_executed"] = True
    summary["psi_max"] = drift["psi_max"]
    summary["status"] = drift["status"]
    summary["branch"] = "retrain_candidate"
    summary["training_source"] = source_info
    report_dir = ROOT / "reports" / "retrain"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "retrain_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--allow-registry", action="store_true")
    args = parser.parse_args()
    result = run_entry(
        Path(args.reference),
        Path(args.current),
        args.tracking_uri,
        Path(args.artifact_dir),
        allow_registry=args.allow_registry,
    )
    print(
        json.dumps(
            {
                "training_executed": result["training_executed"],
                "status": result.get("status") or result.get("stage"),
                "branch": result.get("branch"),
                "version": result.get("version"),
                "stage": result.get("stage"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
