from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.control.spatiotemporal_reservation import (
    ReservationPlan,
    ReservationPlanCandidate,
    ReservationWindow,
)
from src.models.diffusion_dataset_builder import encode_reservation_plan_embedding
from src.models.diffusion_wm import (
    CurrentTrafficSceneProvider,
    DiffusionConditionGuard,
    DiffusionConfig,
    DiffusionPhaseRiskBackend,
    DiffusionReservationRiskBackend,
    PhaseRiskScene,
    ProbabilityCalibrator,
)


@dataclass(frozen=True)
class _Candidate:
    phase_id: str


class _Predictor:
    checkpoint_id = "approved-test-checkpoint"
    control_approved = True

    def __init__(self) -> None:
        self.call_count = 0

    def predict_noise(self, noisy_trajectory, diffusion_step, condition):
        del diffusion_step, condition
        self.call_count += 1
        return np.zeros_like(noisy_trajectory)


class _SceneProvider:
    def scene_for(self, candidate):
        del candidate
        return PhaseRiskScene(
            agent_mask=np.asarray([1.0, 1.0], np.float32),
            collision_pairs=np.asarray([[0, 1]], np.int32),
            collision_radii=np.asarray([0.1, 0.1], np.float32),
        )


class _ReservationRiskSceneProvider:
    def scene_for(self, candidate):
        del candidate
        return PhaseRiskScene(
            agent_mask=np.asarray([1.0, 1.0], np.float32),
            collision_pairs=np.asarray([[0, 1]], np.int32),
            collision_radii=np.asarray([0.1, 0.1], np.float32),
            agent_state=np.zeros((2, 23), np.float32),
        )


class _RiskHead:
    def __init__(self) -> None:
        self.pair_mask: np.ndarray | None = None

    def predict(self, features):
        self.pair_mask = np.asarray(features)
        return np.asarray([0.2], np.float32)


def test_condition_guard_rejects_nonfinite_wrong_shape_and_ood() -> None:
    train = np.asarray(
        [[0.0, 0.0], [0.1, -0.1], [-0.1, 0.1], [0.05, -0.05]], np.float32
    )
    guard = DiffusionConditionGuard.fit(train, quantile=1.0, margin=1.1)

    assert guard.allows(np.asarray([0.0, 0.0], np.float32))
    assert not guard.allows(np.asarray([np.nan, 0.0], np.float32))
    assert not guard.allows(np.asarray([0.0], np.float32))
    assert not guard.allows(np.asarray([100.0, -100.0], np.float32))


def test_probability_calibrator_fits_and_round_trips(tmp_path) -> None:
    probability = np.asarray([0.1, 0.2, 0.6, 0.7], np.float32)
    target = np.asarray([0, 1, 1, 1], np.int8)
    calibrator = ProbabilityCalibrator.fit(probability, target)
    path = tmp_path / "calibrator.json"
    calibrator.save(path)

    restored = ProbabilityCalibrator.load(path)

    assert restored == calibrator
    assert 0.0 <= restored.apply(0.95) <= 1.0
    assert np.mean(np.square(restored.apply(probability) - target)) <= np.mean(
        np.square(probability - target)
    )


def test_logit_probability_calibrator_preserves_strict_risk_order(tmp_path) -> None:
    probability = np.asarray(
        [0.001, 0.01, 0.03, 0.2, 0.6, 0.9, 0.99], np.float32
    )
    target = np.asarray([0, 0, 1, 0, 1, 1, 1], np.int8)
    calibrator = ProbabilityCalibrator.fit_logit_affine(probability, target)
    path = tmp_path / "logit_calibrator.json"
    calibrator.save(path)

    calibrated = np.asarray(calibrator.apply(probability), np.float64)
    restored = ProbabilityCalibrator.load(path)

    assert calibrator.method == "logit_affine_regression"
    assert np.all(np.diff(calibrated) > 0.0)
    assert restored == calibrator


def test_phase_risk_backend_fails_closed_before_model_call_for_unknown_or_ood() -> None:
    predictor = _Predictor()
    guard = DiffusionConditionGuard(
        mean=np.zeros(26, np.float32),
        standard_deviation=np.ones(26, np.float32),
        maximum_rms_z=2.0,
    )
    backend = DiffusionPhaseRiskBackend(
        predictor=predictor,
        config=DiffusionConfig(
            horizon=2,
            samples=2,
            diffusion_steps=1,
            maximum_agents=2,
            trajectory_dimensions=4,
        ),
        scene_provider=_SceneProvider(),
        phase_library={"phase_a": {"phase_id": "phase_a", "movement_ids": []}},
        phase_ids=("phase_a",),
        guard=guard,
    )

    assert backend.collision_probability(
        rssm_latent=np.zeros(2, np.float32), candidate=_Candidate("unknown"), seed=1
    ) == 1.0
    assert backend.collision_probability(
        rssm_latent=np.full(2, 100.0, np.float32), candidate=_Candidate("phase_a"), seed=1
    ) == 1.0
    assert predictor.call_count == 0


@dataclass(frozen=True)
class _State:
    vehicle_id: str
    movement_id: str
    x: float
    y: float


def test_current_scene_provider_uses_dataset_vehicle_id_slots_and_conflicting_pairs() -> None:
    matrix = {
        "matrix": {
            "N_S": {"N_S": {"conflict": False}, "E_S": {"conflict": True}},
            "E_S": {"N_S": {"conflict": True}, "E_S": {"conflict": False}},
        }
    }
    provider = CurrentTrafficSceneProvider(matrix, maximum_agents=2)
    provider.update(
        [
            _State("veh_02", "N_S", 1.0, 0.0),
            _State("veh_01", "E_S", 2.0, 0.0),
            _State("veh_03", "N_S", 0.1, 0.0),
        ]
    )

    scene = provider.scene_for(_Candidate("phase_a"))

    assert scene.agent_mask.tolist() == [1.0, 1.0]
    assert scene.collision_pairs.tolist() == [[0, 1]]
    assert np.allclose(scene.collision_radii, 0.025)
    assert scene.agent_state.shape == (2, 23)
    assert np.array_equal(scene.agent_state[:, 19:23], np.zeros((2, 4)))
    assert scene.agent_state[0, 4:16].sum() == 1.0
    assert scene.agent_state[1, 4:16].sum() == 1.0


def test_current_scene_provider_excludes_same_movement_followers() -> None:
    matrix = {
        "matrix": {
            "E_S": {
                "E_S": {
                    "conflict": True,
                    "conflict_types": ["same_movement"],
                },
                "N_S": {
                    "conflict": True,
                    "conflict_types": ["trajectory_crossing"],
                },
            },
            "N_S": {
                "E_S": {
                    "conflict": True,
                    "conflict_types": ["trajectory_crossing"],
                }
            },
        }
    }
    provider = CurrentTrafficSceneProvider(matrix, maximum_agents=3)
    provider.update(
        [
            _State("veh_01", "E_S", 2.0, 0.0),
            _State("veh_02", "E_S", 1.0, 0.0),
            _State("veh_03", "N_S", 0.0, 2.0),
        ]
    )

    scene = provider.scene_for(_Candidate("phase_a"))

    assert scene.collision_pairs.tolist() == [[0, 2], [1, 2]]


def _reservation_candidate(entry_time: float) -> ReservationPlanCandidate:
    return ReservationPlanCandidate(
        candidate_id=f"reservation_{entry_time}",
        ordering="earliest_arrival",
        planning_time=10.0,
        plan=ReservationPlan(
            reservations=(
                ReservationWindow(
                    "icv", "E_L", entry_time, entry_time + 1.8, entry_time,
                    lane_id="edge_E_0",
                ),
            ),
            rejected_vehicle_ids=(),
            maximum_delay_seconds=0.0,
            safe_conflicting_pair_count=0,
        ),
        feature_vector=(0.0,) * 16,
        feasible=True,
    )


def test_reservation_embedding_encodes_movement_and_entry_time_bucket() -> None:
    early = encode_reservation_plan_embedding(
        _reservation_candidate(10.5), simulation_time=10.0, dimension=64
    )
    late = encode_reservation_plan_embedding(
        _reservation_candidate(13.5), simulation_time=10.0, dimension=64
    )

    assert early.shape == (64,)
    assert not np.array_equal(early, late)
    assert early[:36].sum() == 1.0
    assert late[:36].sum() == 1.0


def test_reservation_diffusion_backend_uses_distinct_plan_condition(tmp_path) -> None:
    predictor = _Predictor()
    audit_path = tmp_path / "conditions.npz"
    backend = DiffusionReservationRiskBackend(
        predictor=predictor,
        config=DiffusionConfig(
            horizon=2,
            samples=2,
            diffusion_steps=1,
            maximum_agents=2,
            trajectory_dimensions=4,
        ),
        scene_provider=_SceneProvider(),
        guard=DiffusionConditionGuard(
            mean=np.zeros(66, np.float32),
            standard_deviation=np.full(66, 10.0, np.float32),
            maximum_rms_z=2.0,
        ),
        condition_audit_path=audit_path,
    )

    result = backend.collision_probabilities(
        rssm_latent=np.zeros(2, np.float32),
        candidates=(_reservation_candidate(10.5), _reservation_candidate(13.5)),
        seeds=(1, 2),
    )

    assert set(result) == {"reservation_10.5", "reservation_13.5"}
    assert all(0.0 <= value <= 1.0 for value in result.values())
    assert predictor.call_count == 2
    assert backend.audit()["reservation_diffusion_prediction_count"] == 2
    assert backend.last_batch_prediction_count == 2
    assert backend.last_batch_ood_count == 0
    with np.load(audit_path, allow_pickle=False) as payload:
        assert payload["condition"].shape == (2, 66)
        assert payload["candidate_id"].tolist() == [
            "reservation_10.5",
            "reservation_13.5",
        ]


def test_reservation_diffusion_backend_exposes_all_ood_batch() -> None:
    backend = DiffusionReservationRiskBackend(
        predictor=_Predictor(),
        config=DiffusionConfig(
            horizon=2,
            samples=2,
            diffusion_steps=1,
            maximum_agents=2,
            trajectory_dimensions=4,
        ),
        scene_provider=_SceneProvider(),
        guard=DiffusionConditionGuard(
            mean=np.zeros(66, np.float32),
            standard_deviation=np.ones(66, np.float32),
            maximum_rms_z=0.01,
        ),
    )

    result = backend.collision_probabilities(
        rssm_latent=np.full(2, 100.0, np.float32),
        candidates=(_reservation_candidate(10.5), _reservation_candidate(13.5)),
        seeds=(1, 2),
    )

    assert set(result.values()) == {1.0}
    assert backend.last_batch_evaluation_count == 2
    assert backend.last_batch_prediction_count == 0
    assert backend.last_batch_ood_count == 2


def test_reservation_supervised_risk_head_receives_square_conflict_mask() -> None:
    risk_head = _RiskHead()
    backend = DiffusionReservationRiskBackend(
        predictor=_Predictor(),
        config=DiffusionConfig(
            horizon=2,
            samples=2,
            diffusion_steps=1,
            maximum_agents=2,
            trajectory_dimensions=4,
        ),
        scene_provider=_ReservationRiskSceneProvider(),
        guard=DiffusionConditionGuard(
            mean=np.zeros(66, np.float32),
            standard_deviation=np.full(66, 10.0, np.float32),
            maximum_rms_z=2.0,
        ),
        risk_head=risk_head,
    )

    result = backend.collision_probability(
        rssm_latent=np.zeros(2, np.float32),
        candidate=_reservation_candidate(10.5),
        seed=1,
    )

    assert 0.0 <= result <= 1.0
    assert risk_head.pair_mask is not None
    assert backend.prediction_count == 1
    assert backend.inference_error_count == 0
