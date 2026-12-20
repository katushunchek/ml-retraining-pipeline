"""Проверки разбиения reference / holdout и точной копии current."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.split_dataset import (  # noqa: E402
    ID_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    model_feature_columns,
    split_raw,
    write_splits,
)


@pytest.fixture(scope="module")
def raw_frame() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "raw" / "breast_cancer.csv")


def test_split_is_reproducible(raw_frame: pd.DataFrame) -> None:
    first_reference, first_holdout = split_raw(raw_frame)
    second_reference, second_holdout = split_raw(raw_frame)
    pd.testing.assert_frame_equal(first_reference, second_reference)
    pd.testing.assert_frame_equal(first_holdout, second_holdout)


def test_rows_are_partitioned_without_loss(raw_frame: pd.DataFrame) -> None:
    reference, holdout = split_raw(raw_frame)
    reference_ids = reference[ID_COLUMN].tolist()
    holdout_ids = holdout[ID_COLUMN].tolist()
    assert len(reference_ids) == len(set(reference_ids))
    assert len(holdout_ids) == len(set(holdout_ids))
    assert set(reference_ids).isdisjoint(holdout_ids)
    assert set(reference_ids) | set(holdout_ids) == set(range(len(raw_frame)))
    assert len(reference) + len(holdout) == len(raw_frame)


def test_stratified_holdout_size_and_labels(raw_frame: pd.DataFrame) -> None:
    reference, holdout = split_raw(raw_frame)
    assert len(holdout) == pytest.approx(len(raw_frame) * TEST_SIZE, abs=2)
    assert len(reference) == len(raw_frame) - len(holdout)

    raw_malignant = int((raw_frame[TARGET_COLUMN] == 0).sum())
    split_malignant = int((reference[TARGET_COLUMN] == 1).sum()) + int(
        (holdout[TARGET_COLUMN] == 1).sum()
    )
    assert split_malignant == raw_malignant
    assert set(reference[TARGET_COLUMN].unique()).issubset({0, 1})
    assert set(holdout[TARGET_COLUMN].unique()).issubset({0, 1})


def test_model_features_exclude_service_columns(raw_frame: pd.DataFrame) -> None:
    reference, _holdout = split_raw(raw_frame)
    features = model_feature_columns(list(reference.columns))
    assert len(features) == 30
    assert ID_COLUMN not in features
    assert TARGET_COLUMN not in features
    assert list(raw_frame.columns) == features + [TARGET_COLUMN]
    assert int(reference.isna().sum().sum()) == 0


def test_saved_files_match_split_and_keep_raw(raw_frame: pd.DataFrame, tmp_path: Path) -> None:
    source = ROOT / "data" / "raw" / "breast_cancer.csv"
    raw_bytes = source.read_bytes()

    project = tmp_path / "project"
    (project / "data" / "raw").mkdir(parents=True)
    (project / "data" / "raw" / "breast_cancer.csv").write_bytes(raw_bytes)
    summary = write_splits(project)

    assert summary["random_state"] == RANDOM_STATE
    assert summary["test_size"] == TEST_SIZE
    reference = pd.read_csv(project / "data" / "splits" / "reference.csv")
    holdout = pd.read_csv(project / "data" / "splits" / "holdout.csv")
    current = pd.read_csv(project / "data" / "processed" / "current.csv")
    expected_reference, expected_holdout = split_raw(raw_frame)
    pd.testing.assert_frame_equal(reference, expected_reference)
    pd.testing.assert_frame_equal(holdout, expected_holdout)
    pd.testing.assert_frame_equal(current, reference)
    assert (project / "data" / "raw" / "breast_cancer.csv").read_bytes() == raw_bytes
    assert source.read_bytes() == raw_bytes
