"""Отдельный шаг решения A/B. Сам по себе Production не меняет без флага --apply."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mlflow_config import tracking_uri as configured_tracking_uri  # noqa: E402

REGISTERED_NAME = "breast_cancer_classifier"


def apply_decision(report: dict, tracking_uri: str, apply: bool) -> dict:
    decision = report.get("decision") or report.get("promotion", {}).get("decision")
    result = {
        "decision": decision,
        "applied": False,
        "production_changed": False,
        "tracking_uri": tracking_uri,
        "reason": report.get("promotion", {}).get("reason"),
    }
    if decision != "PROMOTE" or not apply:
        result["reason"] = (
            result["reason"]
            or "Перевод в Production не выполнялся: решение не PROMOTE или нет флага --apply"
        )
        return result
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    staging = client.get_latest_versions(REGISTERED_NAME, stages=["Staging"])
    if len(staging) != 1:
        raise RuntimeError("Для перевода нужна ровно одна версия Staging")
    version = str(staging[0].version)
    client.transition_model_version_stage(
        name=REGISTERED_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )
    result["applied"] = True
    result["production_changed"] = True
    result["promoted_version"] = version
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(ROOT / "reports" / "ab" / "holdout_evaluation.json"))
    parser.add_argument("--tracking-uri", default=configured_tracking_uri())
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "reports" / "ab" / "promotion_decision.json"))
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    result = apply_decision(report, args.tracking_uri, apply=args.apply)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
