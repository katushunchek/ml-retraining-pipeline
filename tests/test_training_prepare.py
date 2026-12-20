"""Вспомогательная логика обучения: источник данных и состав признаков."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.prepare import (  # noqa: E402
    assert_training_source,
    load_training_config,
    prepare_training_frame,
)


def test_config_matches_architecture() -> None:
    config = load_training_config(ROOT)
    assert config["session_id"] == 42
    assert config["fold"] == 5
    assert config["sort_metric"] == "Recall"
    assert config["n_jobs"] == 1
    assert config["positive_class"] == 1
    assert config["include_models"] == ["lr", "dt", "rf", "gbc", "nb", "lightgbm"]
    assert config["reference_path"] == "data/splits/reference.csv"


def test_only_reference_is_accepted(tmp_path: Path) -> None:
    reference = tmp_path / "data" / "splits" / "reference.csv"
    holdout = tmp_path / "data" / "splits" / "holdout.csv"
    raw = tmp_path / "data" / "raw" / "breast_cancer.csv"
    for path in (reference, holdout, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder", encoding="utf-8")
    assert assert_training_source(reference, tmp_path) == reference.resolve()
    with pytest.raises(ValueError, match="holdout"):
        assert_training_source(holdout, tmp_path)
    with pytest.raises(ValueError, match="исходный"):
        assert_training_source(raw, tmp_path)


def test_prepare_drops_row_id_and_keeps_thirty_features() -> None:
    reference = pd.read_csv(ROOT / "data" / "splits" / "reference.csv")
    prepared = prepare_training_frame(reference)
    assert "row_id" not in prepared.columns
    assert "target" in prepared.columns
    assert prepared.shape[1] == 31
    assert set(prepared["target"].unique()).issubset({0, 1})
    assert int(prepared.isna().sum().sum()) == 0
