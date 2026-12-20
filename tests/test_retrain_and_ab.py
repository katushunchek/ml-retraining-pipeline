"""Ветки drift/no-drift, holdout, трафик, метрики и решение A/B."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ab.evaluate import promotion_decision  # noqa: E402
from drift.simulate import build_shifted_current, load_drift_config  # noqa: E402
from pipeline.decisions import assert_training_frame_allowed, branch_name  # noqa: E402
from serving.router import assignment_for  # noqa: E402
from training.prepare import prepare_training_frame  # noqa: E402
from training.retrain_entry import assert_training_uri, select_training_frame  # noqa: E402


def test_allow_registry_accepts_http_and_isolated_still_blocks_production() -> None:
    assert assert_training_uri("http://mlflow:5000", allow_registry=True) == "http://mlflow:5000"
    with pytest.raises(RuntimeError, match="закрыт"):
        assert_training_uri("http://127.0.0.1:5001", allow_registry=False)


def test_holdout_cannot_be_used_for_training_or_drift_decision() -> None:
    with pytest.raises(ValueError, match="holdout"):
        assert_training_frame_allowed(ROOT / "data" / "splits" / "holdout.csv")
    holdout = pd.read_csv(ROOT / "data" / "splits" / "holdout.csv")
    reference = pd.read_csv(ROOT / "data" / "splits" / "reference.csv")
    assert set(holdout["row_id"]).isdisjoint(set(reference["row_id"]))


def test_retrain_uses_labeled_current_and_not_holdout() -> None:
    prepared, info = select_training_frame(
        ROOT / "data" / "splits" / "reference.csv",
        ROOT / "data" / "processed" / "current.csv",
    )
    holdout = pd.read_csv(ROOT / "data" / "splits" / "holdout.csv")
    current = pd.read_csv(ROOT / "data" / "processed" / "current.csv")
    assert info["used_current_labels"] is True
    assert info["combined_with_reference"] is False
    assert "row_id" not in prepared.columns
    assert len(prepared) == len(current)
    assert set(current["row_id"]).isdisjoint(set(holdout["row_id"]))
    prepare_training_frame(current)


def test_prespecified_shift_is_feature_shift_not_label_change() -> None:
    config = load_drift_config(ROOT)
    reference = pd.read_csv(ROOT / "data" / "splits" / "reference.csv")
    shifted, applied = build_shifted_current(reference, config)
    assert shifted["target"].equals(reference["target"])
    assert len(applied) == 4
    assert config["std_multiplier"] == 1.0


def test_traffic_shares_are_deterministic() -> None:
    ids = [f"share-{index}" for index in range(200)]
    for share, expected in ((0.5, 0.5), (0.3, 0.3), (0.0, 0.0), (1.0, 1.0)):
        assigned = [assignment_for(item, share) for item in ids]
        share_b = assigned.count("B") / len(assigned)
        if share in {0.0, 1.0}:
            assert share_b == expected
        else:
            assert abs(share_b - expected) < 0.12
        assert assigned == [assignment_for(item, share) for item in ids]


def test_decision_labels_cover_promote_keep_and_extend() -> None:
    metrics_a = {"recall": 0.90}
    metrics_b = {"recall": 0.95}
    underpowered = {
        "significance_claimed": False,
        "reason": "мало пар",
        "favors": "B",
        "p_value": 0.2,
    }
    extend = promotion_decision(metrics_a, metrics_b, underpowered)
    assert extend["decision"] == "EXTEND_TEST"
    keep = promotion_decision(metrics_b, metrics_a, underpowered)
    assert keep["decision"] == "KEEP_PRODUCTION"
    powered = {
        "significance_claimed": True,
        "reason": "достаточно пар",
        "favors": "B",
        "p_value": 0.01,
    }
    promote = promotion_decision(metrics_a, metrics_b, powered)
    assert promote["decision"] == "PROMOTE"
    assert promote["promote"] is True


def test_branch_threshold_is_strict() -> None:
    assert branch_name(0.2, True) == "skip_retraining"
    assert branch_name(0.2000001, True) == "retrain_candidate"


def test_ab_decision_config_is_fixed() -> None:
    config = yaml.safe_load((ROOT / "configs" / "ab_decision.yaml").read_text(encoding="utf-8"))
    assert config["alpha"] == 0.05
    assert config["primary_metric"] == "recall"
    assert config["min_discordant_for_claim"] == 25
