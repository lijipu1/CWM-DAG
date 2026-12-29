from __future__ import annotations

from src.evaluation.joint_long_horizon_risk_gate import (
    classification_gate_checks,
)


THRESHOLDS = {
    "minimum_classification_roc_auc": 0.65,
    "minimum_classification_recall": 0.8,
    "maximum_classification_false_positive_rate": 0.35,
    "minimum_classification_brier_skill_score": 0.0,
}


def test_classification_gate_checks_all_frozen_thresholds() -> None:
    checks = classification_gate_checks(
        {
            "roc_auc": 0.7,
            "recall": 0.9,
            "false_positive_rate": 0.2,
            "brier_skill_score": 0.1,
        },
        thresholds=THRESHOLDS,
    )

    assert all(checks.values())


def test_classification_gate_rejects_generalization_failure() -> None:
    checks = classification_gate_checks(
        {
            "roc_auc": 0.429,
            "recall": 0.2,
            "false_positive_rate": 0.235,
            "brier_skill_score": -1.395,
        },
        thresholds=THRESHOLDS,
    )

    assert checks == {
        "classification_roc_auc": False,
        "classification_recall": False,
        "classification_false_positive_rate": True,
        "classification_brier_skill_score": False,
    }
