"""Сравнение reference и current. Holdout в PSI не читается."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from drift.psi import (
    MODERATE_MAX,
    classify_psi,
    feature_psi,
    sample_is_sufficient,
)

HOLDOUT_NAME = "holdout.csv"
ID_COLUMN = "row_id"
TARGET_COLUMN = "target"


def assert_monitoring_path(path: Path) -> Path:
    resolved = Path(path).resolve()
    if resolved.name == HOLDOUT_NAME:
        raise ValueError("holdout.csv нельзя использовать для PSI и для выбора модели")
    return resolved


def shared_feature_names(reference: pd.DataFrame, current: pd.DataFrame) -> list[str]:
    if ID_COLUMN not in reference.columns or TARGET_COLUMN not in reference.columns:
        raise ValueError("В reference нет row_id или target")
    if ID_COLUMN not in current.columns or TARGET_COLUMN not in current.columns:
        raise ValueError("В current нет row_id или target")
    reference_features = [column for column in reference.columns if column not in {ID_COLUMN, TARGET_COLUMN}]
    current_features = [column for column in current.columns if column not in {ID_COLUMN, TARGET_COLUMN}]
    if reference_features != current_features:
        raise ValueError("Схемы признаков reference и current различаются")
    if len(reference_features) < 1:
        raise ValueError("Нет признаков для PSI")
    if ID_COLUMN in reference_features or TARGET_COLUMN in reference_features:
        raise ValueError("row_id или target попали в признаки PSI")
    return reference_features


def compare_frames(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    features = shared_feature_names(reference, current)
    rows = []
    for name in features:
        item = feature_psi(reference[name].to_numpy(), current[name].to_numpy(), name=name)
        reference_values = reference[name].to_numpy(dtype=float)
        current_values = current[name].to_numpy(dtype=float)
        ks_result = ks_2samp(reference_values, current_values, method="asymp")
        item.update(
            {
                "feature": name,
                "ks_statistic": float(ks_result.statistic),
                "ks_pvalue": float(ks_result.pvalue),
                "mean_shift": float(np.mean(current_values) - np.mean(reference_values)),
                "median_shift": float(np.median(current_values) - np.median(reference_values)),
            }
        )
        rows.append(item)
    values = [float(item["psi"]) for item in rows]
    max_psi = float(max(values))
    mean_psi = float(np.mean(values))
    sufficient = sample_is_sufficient(len(reference), len(current))
    status = classify_psi(max_psi)
    retrain = bool(sufficient and max_psi > MODERATE_MAX)
    ranked = sorted(rows, key=lambda item: item["psi"], reverse=True)
    return {
        "feature_count": len(features),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "sample_sufficient": sufficient,
        "min_rows": 30,
        "psi_mean": mean_psi,
        "psi_max": max_psi,
        "status": status if sufficient else "insufficient_sample",
        "retrain": retrain,
        "threshold": MODERATE_MAX,
        "rule": "Переобучение только если выборки достаточны и максимальный PSI строго больше 0.2",
        "features": rows,
        "top_features": [
            {"feature": item["feature"], "psi": item["psi"], "status": item["status"]}
            for item in ranked[:5]
        ],
        "holdout_used": False,
    }


def load_monitoring_frame(path: Path) -> pd.DataFrame:
    resolved = assert_monitoring_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Файл мониторинга не найден: {resolved}")
    frame = pd.read_csv(resolved)
    if frame.empty:
        raise ValueError(f"Файл мониторинга пуст: {resolved.name}")
    return frame


def write_drift_reports(result: dict, directory: Path) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "latest.json"
    csv_path = directory / "features.csv"
    markdown_path = directory / "latest.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(result["features"]).to_csv(csv_path, index=False)
    lines = [
        "# Отчёт PSI",
        "",
        f"- Строк reference: {result['reference_rows']}",
        f"- Строк current: {result['current_rows']}",
        f"- Признаков: {result['feature_count']}",
        f"- Средний PSI: {result['psi_mean']:.6f}",
        f"- Максимальный PSI: {result['psi_max']:.6f}",
        f"- Состояние: {result['status']}",
        f"- Переобучение: {'да' if result['retrain'] else 'нет'}",
        "",
        "Holdout в этот расчёт не входил.",
        "",
        "| Признак | PSI | Статус |",
        "| --- | ---: | --- |",
    ]
    for item in sorted(result["features"], key=lambda row: row["psi"], reverse=True):
        lines.append(f"| {item['feature']} | {item['psi']:.6f} | {item['status']} |")
    lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(markdown_path)}
