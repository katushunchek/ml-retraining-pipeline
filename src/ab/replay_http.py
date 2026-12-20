"""Лабораторная переигровка holdout через HTTP Flask.

Истинные метки в запрос не передаются. Они присоединяются после ответа.
Повтор одних и тех же строк не увеличивает независимую выборку: каждый row_id
отправляется один раз.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ab.evaluate import evaluate_pair, write_report  # noqa: E402
from data.split_dataset import model_feature_columns  # noqa: E402


class LoggedModel:
    """Обёртка, чтобы evaluate_pair мог считать уже полученные HTTP-ответы."""

    def __init__(self, predictions, probabilities):
        self._predictions = predictions
        self._probabilities = probabilities
        self.named_steps = {"trained_model": type("Estimator", (), {"classes_": [0, 1]})()}

    def predict(self, frame):
        return self._predictions

    def predict_proba(self, frame):
        import numpy as np

        positive = self._probabilities
        return np.column_stack([1.0 - positive, positive])


def set_share(path: Path, share: float) -> None:
    path.write_text(f"model_b_share: {share}\n", encoding="utf-8")


def replay(base_url: str, holdout_path: Path, request_kind: str) -> dict:
    holdout = pd.read_csv(holdout_path)
    features = model_feature_columns(list(holdout.columns))
    rows = []
    for record in holdout.to_dict(orient="records"):
        payload = {
            "request_id": f"{request_kind}-holdout-{int(record['row_id'])}",
            "request_kind": request_kind,
            "features": {name: float(record[name]) for name in features},
        }
        response = requests.post(f"{base_url.rstrip('/')}/predict", json=payload, timeout=30)
        response.raise_for_status()
        body = response.json()
        rows.append(
            {
                "row_id": int(record["row_id"]),
                "target": int(record["target"]),
                "request_id": body["request_id"],
                "model": body["model"],
                "model_version": body["model_version"],
                "stage": body["stage"],
                "prediction": int(body["prediction"]),
                "probability": float(body["probability"]),
                "bucket": int(body["bucket"]),
            }
        )
    return {"n": len(rows), "rows": rows, "request_kind": request_kind}


def traffic_summary(rows: list[dict]) -> dict:
    total = len(rows)
    counts = {"A": 0, "B": 0}
    for row in rows:
        counts[row["model"]] = counts.get(row["model"], 0) + 1
    return {
        "n": total,
        "counts": counts,
        "share_b": 0.0 if total == 0 else counts.get("B", 0) / total,
        "share_a": 0.0 if total == 0 else counts.get("A", 0) / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--holdout", default=str(ROOT / "data" / "splits" / "holdout.csv"))
    parser.add_argument("--share", type=float, default=None)
    parser.add_argument("--request-kind", default="evaluation")
    parser.add_argument("--output", default=str(ROOT / "reports" / "ab" / "http_replay.json"))
    args = parser.parse_args()
    traffic_path = ROOT / "configs" / "traffic.yaml"
    original = traffic_path.read_text(encoding="utf-8")
    try:
        if args.share is not None:
            set_share(traffic_path, args.share)
        result = replay(args.base_url, Path(args.holdout), args.request_kind)
        result["traffic"] = traffic_summary(result["rows"])
        result["configured_share"] = yaml.safe_load(traffic_path.read_text(encoding="utf-8"))
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"n": result["n"], "traffic": result["traffic"]}, ensure_ascii=False))
    finally:
        if args.share is not None:
            traffic_path.write_text(original, encoding="utf-8")


if __name__ == "__main__":
    main()
