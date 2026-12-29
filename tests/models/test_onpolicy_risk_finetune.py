from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/114_finetune_reservation_risk_head_onpolicy.py"
SPEC = importlib.util.spec_from_file_location("onpolicy_risk_finetune", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class _IdentityTrainer:
    @staticmethod
    def predict(features: np.ndarray) -> np.ndarray:
        return np.asarray(features[:, 0], np.float64)


class _TaggedCalibrator:
    calls = 0

    def __init__(self, tag: str, offset: float) -> None:
        self.method = tag
        self.input_knots = (0.0, 1.0)
        self.output_values = (offset, 1.0)
        self._offset = offset

    @classmethod
    def fit_logit_affine(
        cls, probability: np.ndarray, target: np.ndarray
    ) -> _TaggedCalibrator:
        del probability, target
        cls.calls += 1
        if cls.calls == 1:
            return cls("offline_audit", 0.0)
        return cls("online_runtime", 0.05)

    def apply(self, probability: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(probability) + self._offset, 0.0, 1.0)


def test_calibration_keeps_offline_audit_and_runtime_domains_separate(
    monkeypatch,
) -> None:
    _TaggedCalibrator.calls = 0
    monkeypatch.setattr(MODULE, "ProbabilityCalibrator", _TaggedCalibrator)
    offline_features = np.asarray(
        [[0.1], [0.2], [0.8], [0.9], [0.1], [0.2], [0.8], [0.9]],
        np.float32,
    )
    online_features = np.asarray(
        [[0.1], [0.2], [0.8], [0.9], [0.1], [0.2], [0.8], [0.9]],
        np.float32,
    )
    target = np.asarray([0, 0, 1, 1, 0, 0, 1, 1], np.float32)

    result = MODULE._calibrate_and_gate(
        trainer=_IdentityTrainer(),
        offline_features=offline_features,
        offline_target=target,
        offline_calibration=np.arange(4),
        offline_gate=np.arange(4, 8),
        online_features=online_features,
        online_target=target,
        online_tune=np.arange(4),
        online_validation=np.arange(4, 8),
    )

    assert _TaggedCalibrator.calls == 2
    assert result["runtime_calibration_domain"] == "executed_onpolicy_candidates"
    assert result["method"] == "online_runtime"
    assert result["calibrator"]["output_values"][0] == 0.05
    assert result["offline_audit_calibrator"]["method"] == "offline_audit"
    assert result["decision_threshold"] == result["threshold_selection"][
        "runtime_decision_threshold"
    ]
    assert result["offline_audit_threshold"] == result["threshold_selection"][
        "offline_audit_threshold"
    ]
