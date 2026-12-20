"""PSI, пороги, синтетический сдвиг и защита holdout."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drift.check import assert_monitoring_path, compare_frames, load_monitoring_frame  # noqa: E402
from drift.psi import classify_psi, feature_psi  # noqa: E402
from drift.synthetic import shifted_copy, write_synthetic  # noqa: E402
from pipeline.decisions import branch_name  # noqa: E402


def _frame(rows: int, shift: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=rows) + shift
    return pd.DataFrame(
        {
            "row_id": np.arange(rows),
            "x": values,
            "target": np.tile([0, 1], rows // 2),
        }
    )


def test_identical_frames_have_no_drift() -> None:
    reference = _frame(80)
    result = compare_frames(reference, reference.copy())
    assert result["status"] == "no_drift"
    assert result["retrain"] is False
    assert result["psi_max"] <= 0.1
    assert result["holdout_used"] is False


def test_large_shift_is_significant_and_reproducible() -> None:
    reference = _frame(120, seed=1)
    current = shifted_copy(reference, "x", mode="add", magnitude=8.0)
    first = compare_frames(reference, current)
    second = compare_frames(reference, current)
    assert first["status"] == "significant"
    assert first["retrain"] is True
    assert first["psi_max"] == pytest.approx(second["psi_max"])
    assert branch_name(first["psi_max"], first["sample_sufficient"]) == "retrain_candidate"


def test_threshold_boundary_does_not_retrain() -> None:
    assert classify_psi(0.2) == "moderate"
    assert classify_psi(0.2 + 1e-12) == "significant"
    assert branch_name(0.2, True) == "skip_retraining"
    assert branch_name(0.2000001, True) == "retrain_candidate"


def test_moderate_shift_stays_at_or_below_retrain_rule() -> None:
    reference = _frame(200, seed=2)
    current = shifted_copy(reference, "x", mode="add", magnitude=0.15)
    result = compare_frames(reference, current)
    assert result["status"] in {"no_drift", "moderate"}
    assert result["retrain"] is False


def test_constant_column_with_same_value_is_near_zero() -> None:
    reference = _frame(40)
    reference["x"] = 3.0
    current = reference.copy()
    item = feature_psi(reference["x"].to_numpy(), current["x"].to_numpy(), name="x")
    assert item["zero_bin_smoothed"] is True
    assert item["psi"] < 0.1


def test_constant_column_that_changes_is_not_zero() -> None:
    reference = _frame(40)
    reference["x"] = 3.0
    current = reference.copy()
    current["x"] = 9.0
    item = feature_psi(reference["x"].to_numpy(), current["x"].to_numpy(), name="x")
    assert item["psi"] > 0.2


def test_nan_infinity_and_schema_are_rejected() -> None:
    reference = _frame(40)
    current = reference.copy()
    current.loc[0, "x"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compare_frames(reference, current)
    current = reference.copy()
    current.loc[0, "x"] = np.inf
    with pytest.raises(ValueError, match="бесконеч"):
        compare_frames(reference, current)
    broken = reference.drop(columns=["x"])
    with pytest.raises(ValueError, match="Схемы"):
        compare_frames(reference, broken)


def test_small_sample_does_not_retrain_even_after_shift() -> None:
    reference = _frame(12, seed=3)
    current = shifted_copy(reference, "x", mode="add", magnitude=10.0)
    result = compare_frames(reference, current)
    assert result["sample_sufficient"] is False
    assert result["status"] == "insufficient_sample"
    assert result["retrain"] is False


def test_holdout_path_and_protected_synthetic_write_are_rejected(tmp_path: Path) -> None:
    holdout = tmp_path / "holdout.csv"
    holdout.write_text("row_id,x,target\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holdout"):
        assert_monitoring_path(holdout)
    with pytest.raises(FileNotFoundError):
        load_monitoring_frame(tmp_path / "missing.csv")
    with pytest.raises(ValueError, match="current.csv"):
        write_synthetic(_frame(4), tmp_path / "current.csv")


def test_project_reference_and_current_do_not_request_retraining() -> None:
    reference = pd.read_csv(ROOT / "data" / "splits" / "reference.csv")
    current = pd.read_csv(ROOT / "data" / "processed" / "current.csv")
    result = compare_frames(reference, current)
    assert result["feature_count"] == 30
    assert result["retrain"] is False
    assert result["status"] == "no_drift"
