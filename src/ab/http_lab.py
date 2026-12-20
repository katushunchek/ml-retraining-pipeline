"""Лабораторные HTTP-проверки Flask: маршрутизация, holdout, rollback.

Истинные метки в запрос не передаются. Каждый holdout row_id отправляется один раз.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.split_dataset import model_feature_columns  # noqa: E402

BASE = "http://127.0.0.1:8000"


def _sample_features() -> dict:
    reference = pd.read_csv(ROOT / "data" / "splits" / "reference.csv")
    features = model_feature_columns(list(reference.columns))
    return {name: float(reference.iloc[0][name]) for name in features}


def _set_share(share: float) -> None:
    (ROOT / "configs" / "traffic.yaml").write_text(f"model_b_share: {share}\n", encoding="utf-8")


def _predict(payload: dict) -> requests.Response:
    return requests.post(f"{BASE}/predict", json=payload, timeout=15)


def run() -> dict:
    traffic_path = ROOT / "configs" / "traffic.yaml"
    original = traffic_path.read_text(encoding="utf-8")
    sample = _sample_features()
    evidence = {"health": requests.get(f"{BASE}/health", timeout=10).json()}
    bad = []
    cases = [
        ("missing_features", {"request_id": "bad-1"}),
        ("non_numeric", {"request_id": "bad-2", "features": {**sample, next(iter(sample)): "abc"}}),
        ("extra", {"request_id": "bad-5", "features": {**sample, "extra": 1.0}}),
    ]
    raw = requests.post(
        f"{BASE}/predict",
        data="not-json",
        headers={"Content-Type": "application/json"},
        timeout=10,
    )
    bad.append({"case": "not_json", "status": raw.status_code, "body": raw.json()})
    for name, payload in cases:
        response = _predict(payload)
        bad.append({"case": name, "status": response.status_code, "body": response.json()})
    feature = next(iter(sample))
    for name, token in (("nan", "NaN"), ("inf", "Infinity")):
        parts = [f'"{key}": {value}' for key, value in sample.items() if key != feature]
        parts.append(f'"{feature}": {token}')
        encoded = '{"request_id":"bad-' + name + '","features":{' + ", ".join(parts) + "}}"
        response = requests.post(
            f"{BASE}/predict",
            data=encoded,
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
        bad.append({"case": name, "status": response.status_code, "body": response.json()})
    evidence["invalid"] = bad

    routing = []
    try:
        for share in (0.5, 0.3, 0.0):
            _set_share(share)
            rows = []
            for index in range(114):
                rows.append(
                    _predict(
                        {
                            "request_id": f"routing-{share}-{index}",
                            "request_kind": "routing",
                            "features": sample,
                        }
                    ).json()
                )
            repeat = _predict(
                {
                    "request_id": f"routing-{share}-0",
                    "request_kind": "routing",
                    "features": sample,
                }
            ).json()
            counts = {"A": 0, "B": 0}
            for row in rows:
                counts[row["model"]] += 1
            routing.append(
                {
                    "share": share,
                    "n": 114,
                    "counts": counts,
                    "observed_b": counts["B"] / 114,
                    "repeat_same_model": repeat["model"] == rows[0]["model"],
                    "versions": sorted({(row["model"], row["model_version"], row["stage"]) for row in rows}),
                    "sample_response": rows[0],
                }
            )
        evidence["routing"] = routing

        _set_share(0.0)
        rollback_rows = [
            _predict({"request_id": f"rollback-{index}", "request_kind": "rollback", "features": sample}).json()
            for index in range(20)
        ]
        evidence["rollback"] = {
            "share": 0.0,
            "n": 20,
            "all_a": all(row["model"] == "A" and row["stage"] == "Production" for row in rollback_rows),
            "sample": rollback_rows[0],
        }

        _set_share(0.5)
        holdout = pd.read_csv(ROOT / "data" / "splits" / "holdout.csv")
        features = model_feature_columns(list(holdout.columns))
        http_rows = []
        for record in holdout.to_dict(orient="records"):
            payload = {
                "request_id": f"evaluation-holdout-{int(record['row_id'])}",
                "request_kind": "evaluation",
                "features": {name: float(record[name]) for name in features},
            }
            body = _predict(payload).json()
            http_rows.append(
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
        counts = {"A": 0, "B": 0}
        for row in http_rows:
            counts[row["model"]] += 1
        evidence["http_holdout"] = {
            "n": len(http_rows),
            "independent_rows": 114,
            "repeated": False,
            "counts": counts,
            "share_b": counts["B"] / len(http_rows),
            "rows": http_rows,
        }
        evidence["smoke"] = _predict(
            {"request_id": "smoke-1", "request_kind": "smoke", "features": sample}
        ).json()
        evidence["demo"] = _predict(
            {"request_id": "demo-1", "request_kind": "demo", "features": sample}
        ).json()
    finally:
        traffic_path.write_text(original, encoding="utf-8")

    output = ROOT / "reports" / "ab" / "http_lab.json"
    output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return evidence


def main() -> None:
    evidence = run()
    summary = {
        "health": evidence["health"],
        "invalid": [(item["case"], item["status"]) for item in evidence["invalid"]],
        "routing": [
            {key: item[key] for key in ("share", "counts", "observed_b", "repeat_same_model")}
            for item in evidence["routing"]
        ],
        "rollback_all_a": evidence["rollback"]["all_a"],
        "http_holdout_counts": evidence["http_holdout"]["counts"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
