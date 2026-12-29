from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.agents.roadside.joint_observation import (
    JointObservationConfig,
    JointSceneEncoder,
)
from src.control.joint_coordination import (
    CoordinatedVehiclePassage,
    JointCoordinationAction,
    JointCoordinationContext,
    JointCoordinationPlan,
    VehiclePassageIntent,
)
from src.models.diffusion_wm import DiffusionConditionGuard, DiffusionConfig
from src.models.joint_diffusion_wm import (
    JOINT_AGENT_CONDITION_DIMENSION,
    JointKinematicTrajectoryProjector,
    JointPlanDiffusionRiskBackend,
    JointPlanRiskSceneBuilder,
    encode_joint_plan_embedding,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _CollidingPredictor:
    checkpoint_id = "joint-diffusion"
    control_approved = True
    agent_condition_dimension = JOINT_AGENT_CONDITION_DIMENSION

    def sample_trajectories(
        self,
        initial: np.ndarray,
        noises: np.ndarray,
        condition: object,
    ) -> np.ndarray:
        del noises, condition
        return np.zeros_like(initial)


def test_joint_plan_embedding_contains_timeline_not_phase_identity() -> None:
    action, plan = _action_plan()

    embedding = encode_joint_plan_embedding(
        plan,
        action,
        dimension=128,
        planning_horizon_seconds=12.0,
    )

    assert embedding.shape == (128,)
    assert np.count_nonzero(embedding[:48]) == 1
    assert embedding[72] > 0.0
    assert embedding[73] > 0.0


def test_joint_diffusion_attributes_icv_hdv_pair_risk_to_controlled_icv() -> None:
    action, plan = _action_plan()
    context = _context()
    builder = JointPlanRiskSceneBuilder(
        _conflict_matrix(),
        maximum_agents=4,
        junction_center=(0.0, 0.0),
    )
    backend = JointPlanDiffusionRiskBackend(
        predictor=_CollidingPredictor(),
        config=DiffusionConfig(
            horizon=2,
            samples=4,
            diffusion_steps=1,
            maximum_agents=4,
            trajectory_dimensions=4,
        ),
        scene_builder=builder,
        guard=DiffusionConditionGuard(
            mean=np.zeros(130, np.float32),
            standard_deviation=np.full(130, 10.0, np.float32),
            maximum_rms_z=10.0,
        ),
        enable_kinematic_projection=False,
    )

    assessment = backend.assess(
        rssm_latent=np.zeros(2, np.float32),
        context=context,
        action=action,
        plan=plan,
        seed=3,
    )

    assert assessment.status == "predicted"
    assert assessment.collision_probability == 1.0
    assert assessment.pair_collision_probabilities[("icv", "hdv")] == 1.0
    assert assessment.highest_risk_controlled_vehicle_ids(plan, action) == ("icv",)


def test_joint_kinematic_projection_enforces_bounded_continuous_motion() -> None:
    raw = np.zeros((2, 5, 2, 4), np.float32)
    raw[..., 0] = np.asarray([0.8, -0.8])[None, None, :]
    raw[..., 1] = np.linspace(-0.5, 0.5, 5)[None, :, None]
    raw[..., 2] = np.asarray([-0.5, 1.2])[None, None, :]
    raw[..., 3] = np.asarray([-1.0, 1.0])[None, None, :]
    state = np.zeros((2, JOINT_AGENT_CONDITION_DIMENSION), np.float32)
    state[:, 2] = 0.4
    state[0, 4 + 1] = 1.0  # E_S
    state[1, 4 + 10] = 1.0  # N_S
    projector = JointKinematicTrajectoryProjector()

    projected, audit = projector.project(
        raw, state, np.ones(2, np.float32)
    )

    assert projected.shape == raw.shape
    assert np.isfinite(projected).all()
    assert np.all((projected[..., 2] >= 0.0) & (projected[..., 2] <= 0.75))
    assert np.all((projected[..., 3] >= -0.45) & (projected[..., 3] <= 0.3))
    assert audit["raw_speed_violation_count"] > 0
    assert audit["raw_acceleration_violation_count"] > 0
    assert audit["projected_speed_violation_count"] == 0
    assert audit["projected_acceleration_violation_count"] == 0
    assert audit["maximum_projected_kinematic_residual_m"] < 1.0e-5
    assert audit["all_projected_dynamics_valid"]


def test_joint_scene_excludes_nonconflicting_parallel_icvs_from_risk_pairs() -> None:
    action, plan = _action_plan(second_icv=True)
    context = _context(second_icv=True)
    scene = JointPlanRiskSceneBuilder(
        _conflict_matrix(),
        maximum_agents=4,
    ).build(context, plan, action)

    assert scene.controlled_icv_ids == frozenset({"icv", "parallel"})
    assert scene.collision_pairs.shape == (0, 2)


def _action_plan(
    *, second_icv: bool = False
) -> tuple[JointCoordinationAction, JointCoordinationPlan]:
    intents = [VehiclePassageIntent("icv", 0.9, 3.0, 9.0, 0.5)]
    passages = [_passage("icv", "E_S", "east_1")]
    if second_icv:
        intents.append(VehiclePassageIntent("parallel", 0.8, 3.0, 9.0, 0.5))
        passages.append(_passage("parallel", "E_S", "east_2"))
    action = JointCoordinationAction(0.0, tuple(intents), "test_joint_actor")
    plan = JointCoordinationPlan(
        simulation_time=0.0,
        passages=tuple(passages),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=len(passages),
        source="test_joint_projection",
    )
    return action, plan


def _passage(
    vehicle_id: str, movement_id: str, lane_id: str
) -> CoordinatedVehiclePassage:
    return CoordinatedVehiclePassage(
        vehicle_id=vehicle_id,
        movement_id=movement_id,
        lane_id=lane_id,
        target_stopline_time=3.0,
        target_crossing_speed=9.0,
        earliest_arrival_time=2.8,
        latest_no_stop_arrival_time=3.5,
        requires_stop=False,
        priority=0.9,
        projection_delay_seconds=0.0,
    )


def _context(*, second_icv: bool = False) -> JointCoordinationContext:
    states = [_state("icv", "ICV", "E_S", "east_1", 25.0, 0.0)]
    if second_icv:
        states.append(_state("parallel", "ICV", "E_S", "east_2", 24.0, 1.0))
    else:
        states.append(_state("hdv", "HDV", "N_S", "north_1", 20.0, 2.0))
    encoder = JointSceneEncoder(
        JointObservationConfig(maximum_icvs=2, maximum_hdvs=2),
        junction_center=(0.0, 0.0),
    )
    encoding = encoder.encode(states, simulation_time=0.0)
    return JointCoordinationContext(
        simulation_time=0.0,
        requests=(),
        vehicle_states=tuple(states),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=encoding,
        icv_slot_vehicle_ids=encoding.icv_slot_vehicle_ids,
    )


def _state(
    vehicle_id: str,
    vehicle_type: str,
    movement_id: str,
    lane_id: str,
    distance: float,
    y: float,
) -> SimpleNamespace:
    return SimpleNamespace(
        vehicle_id=vehicle_id,
        vehicle_type=vehicle_type,
        movement_id=movement_id,
        lane_id=lane_id,
        distance_to_stop_line=distance,
        speed=8.0,
        acceleration=0.0,
        waiting_time=0.0,
        inside_target_junction=False,
        x=distance,
        y=y,
    )


def _conflict_matrix() -> dict[str, object]:
    return json.loads(
        (
            PROJECT_ROOT / "data/metadata/junction_82_conflict_matrix.json"
        ).read_text(encoding="utf-8")
    )
