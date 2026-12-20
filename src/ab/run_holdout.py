"""Парное offline-сравнение Production и Staging на одном holdout.

Стадии Registry этот скрипт не меняет. Holdout в обучение не передаётся.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlflow.sklearn
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ab.evaluate import evaluate_pair, write_report  # noqa: E402
from data.split_dataset import model_feature_columns  # noqa: E402
from mlflow_config import tracking_uri as configured_tracking_uri  # noqa: E402
from serving.app import load_registry_models  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracking-uri", default=configured_tracking_uri())
    parser.add_argument("--holdout", default=str(ROOT / "data" / "splits" / "holdout.csv"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "ab"))
    args = parser.parse_args()
    loaded = load_registry_models(args.tracking_uri)
    if "B" not in loaded["models"]:
        raise RuntimeError("Для парного сравнения нужна модель Staging")
    holdout = pd.read_csv(args.holdout)
    features = holdout.loc[:, model_feature_columns(list(holdout.columns))]
    labels = holdout["target"]
    result = evaluate_pair(
        {"A": loaded["models"]["A"]["model"], "B": loaded["models"]["B"]["model"]},
        features,
        labels,
    )
    result["source"] = {
        "tracking_uri": args.tracking_uri,
        "holdout": "data/splits/holdout.csv",
        "production_version": loaded["models"]["A"]["version"],
        "staging_version": loaded["models"]["B"]["version"],
        "production_estimator": loaded["models"]["A"]["estimator"],
        "staging_estimator": loaded["models"]["B"]["estimator"],
        "independent_rows": int(len(holdout)),
        "repeated_rows_counted_as_new_sample": False,
    }
    write_report(result, Path(args.output))
    Path(args.output, "holdout_evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"n": result["n"], "decision": result["decision"], "recall_a": result["production"]["recall"], "recall_b": result["staging"]["recall"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
