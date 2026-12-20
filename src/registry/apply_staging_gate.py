"""Проверка допуска версии 1 в Staging. Новая версия модели не создаётся."""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from pathlib import Path

import pandas as pd
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from registry.baseline import most_frequent_dummy_recall  # noqa: E402
from registry.gate import staging_decision  # noqa: E402
from mlflow_config import tracking_uri  # noqa: E402
from training.prepare import (  # noqa: E402
    assert_training_source,
    load_training_config,
    prepare_training_frame,
)

REGISTERED_NAME = "breast_cancer_classifier"
MODEL_VERSION = "1"
LIGHTGBM_RECALL = 0.9484


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mlruns_manifest() -> str:
    lines = []
    for path in sorted(item for item in (ROOT / "mlruns").rglob("*") if item.is_file()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.stat().st_size}  {path.relative_to(ROOT).as_posix()}")
    return "\n".join(lines) + "\n"


def evaluate() -> dict:
    config = load_training_config(ROOT)
    source = assert_training_source(ROOT / config["reference_path"], ROOT)
    prepared = prepare_training_frame(pd.read_csv(source))
    summary = json.loads((ROOT / "reports" / "training_summary.json").read_text(encoding="utf-8"))
    saved_recall = float(summary["best_model_metrics"]["Recall"])
    if saved_recall != LIGHTGBM_RECALL:
        raise RuntimeError(
            f"Сохранённый Recall LightGBM {saved_recall} не равен {LIGHTGBM_RECALL}"
        )

    before_manifest = _mlruns_manifest()
    model_path = ROOT / "models" / "breast_cancer_reference.pkl"
    before_model = _sha256(model_path)
    baseline = most_frequent_dummy_recall(prepared, config)
    decision = staging_decision(saved_recall, baseline["recall_rounded"])

    client = MlflowClient(tracking_uri=tracking_uri())
    before = client.get_model_version(REGISTERED_NAME, MODEL_VERSION)
    versions_before = [item.version for item in client.search_model_versions(f"name='{REGISTERED_NAME}'")]
    if decision["admitted"]:
        client.transition_model_version_stage(
            name=REGISTERED_NAME,
            version=MODEL_VERSION,
            stage=decision["stage"],
            archive_existing_versions=False,
        )
    after = client.get_model_version(REGISTERED_NAME, MODEL_VERSION)
    versions_after = [item.version for item in client.search_model_versions(f"name='{REGISTERED_NAME}'")]
    if versions_after != versions_before:
        raise RuntimeError("Набор версий Registry изменился")
    if after_manifest_changed(before_manifest) or _sha256(model_path) != before_model:
        raise RuntimeError("mlruns/ или исходная модель изменились")

    report = {
        "lightgbm_recall": saved_recall,
        "lightgbm_source": "reports/training_summary.json",
        "dummy": baseline,
        "comparison": {
            "lightgbm_recall": saved_recall,
            "dummy_recall": baseline["recall_rounded"],
            "dummy_recall_mean": baseline["recall_mean"],
            "lightgbm_higher": saved_recall > baseline["recall_rounded"],
        },
        "decision": decision,
        "registry": {
            "name": REGISTERED_NAME,
            "version": MODEL_VERSION,
            "stage_before": before.current_stage,
            "stage_after": after.current_stage,
            "versions": versions_after,
        },
        "holdout_used": False,
        "retrained": False,
        "new_version_created": False,
    }
    report_path = ROOT / "reports" / "registry" / "staging_gate.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def after_manifest_changed(before: str) -> bool:
    return _mlruns_manifest() != before


def main() -> None:
    try:
        report = evaluate()
    except Exception:
        path = ROOT / "reports" / "registry" / "staging_gate_error.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    error_path = ROOT / "reports" / "registry" / "staging_gate_error.txt"
    if error_path.exists():
        error_path.unlink()
    print(f"lightgbm_recall={report['lightgbm_recall']}")
    print(f"dummy_recall={report['dummy']['recall_rounded']}")
    print(f"admitted={report['decision']['admitted']}")
    print(f"stage={report['registry']['stage_after']}")


if __name__ == "__main__":
    main()
