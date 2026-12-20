"""Один цикл мониторинга. Обучение выключено, пока его явно не включили."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from drift.check import compare_frames, load_monitoring_frame, write_drift_reports  # noqa: E402
from pipeline.decisions import branch_name  # noqa: E402


def run_monitoring(
    reference_path: Path,
    current_path: Path,
    output_dir: Path,
) -> dict:
    reference = load_monitoring_frame(reference_path)
    current = load_monitoring_frame(current_path)
    result = compare_frames(reference, current)
    result["reference_path"] = str(Path(reference_path))
    result["current_path"] = str(Path(current_path))
    result["branch"] = branch_name(result["psi_max"], result["sample_sufficient"])
    result["training_executed"] = False
    result["holdout_used"] = False
    paths = write_drift_reports(result, output_dir)
    result["reports"] = paths
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="PSI reference против current")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run_monitoring(Path(args.reference), Path(args.current), Path(args.output))
    print(json.dumps({"status": result["status"], "branch": result["branch"], "retrain": result["retrain"]}))


if __name__ == "__main__":
    main()
