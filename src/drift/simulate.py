"""Воспроизводимая синтетическая текущая партия.

Сдвиг применяется только к заранее выбранным признакам. Метки не меняются.
Это имитация feature shift, не доказанный concept drift.
Исходные current.csv, reference.csv и holdout.csv не перезаписываются молча.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from drift.check import compare_frames, load_monitoring_frame  # noqa: E402
from drift.synthetic import shifted_copy  # noqa: E402


def load_drift_config(root: Path | None = None) -> dict:
    root = ROOT if root is None else root
    with (root / "configs" / "drift.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_shifted_current(reference: pd.DataFrame, config: dict) -> pd.DataFrame:
    shifted = reference.copy()
    multiplier = float(config["std_multiplier"])
    mode = str(config["mode"])
    applied = []
    for feature in config["features"]:
        magnitude = float(reference[feature].std(ddof=0) * multiplier)
        shifted = shifted_copy(shifted, feature, mode=mode, magnitude=magnitude)
        applied.append({"feature": feature, "mode": mode, "magnitude": magnitude})
    if "target" in reference.columns:
        if not shifted["target"].equals(reference["target"]):
            raise RuntimeError("Симуляция не должна менять метки")
    return shifted, applied


def write_simulation(root: Path | None = None, apply_to_current: bool = False) -> dict:
    root = ROOT if root is None else root
    config = load_drift_config(root)
    current_path = root / config["source_current"]
    baseline_path = root / config["baseline_copy"]
    drift_path = root / config["drift_copy"]
    reference_path = root / config["reference"]
    if not baseline_path.exists():
        shutil.copy2(current_path, baseline_path)
    reference = load_monitoring_frame(reference_path)
    shifted, applied = build_shifted_current(reference, config)
    drift_path.parent.mkdir(parents=True, exist_ok=True)
    shifted.to_csv(drift_path, index=False)
    comparison = compare_frames(reference, shifted)
    report = {
        "kind": "synthetic_feature_shift",
        "concept_drift_claimed": False,
        "seed": int(config["seed"]),
        "mode": config["mode"],
        "std_multiplier": float(config["std_multiplier"]),
        "applied": applied,
        "baseline_copy": str(baseline_path.relative_to(root)),
        "drift_copy": str(drift_path.relative_to(root)),
        "psi_max": comparison["psi_max"],
        "psi_mean": comparison["psi_mean"],
        "status": comparison["status"],
        "retrain": comparison["retrain"],
        "holdout_used": False,
        "labels_unchanged": True,
        "applied_to_current": False,
    }
    if apply_to_current:
        shutil.copy2(drift_path, current_path)
        report["applied_to_current"] = True
    out = root / "reports" / "drift" / "simulation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def restore_current(root: Path | None = None) -> Path:
    root = ROOT if root is None else root
    config = load_drift_config(root)
    baseline_path = root / config["baseline_copy"]
    current_path = root / config["source_current"]
    if not baseline_path.is_file():
        raise FileNotFoundError("Нет сохранённой копии current_baseline.csv")
    shutil.copy2(baseline_path, current_path)
    return current_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if args.restore:
        path = restore_current()
        print(json.dumps({"restored": str(path)}))
        return
    report = write_simulation(apply_to_current=args.apply)
    print(json.dumps({"psi_max": report["psi_max"], "retrain": report["retrain"], "status": report["status"]}))


if __name__ == "__main__":
    main()
