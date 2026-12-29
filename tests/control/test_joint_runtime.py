from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.control.joint_coordination import (
    JointCoordinationConfig,
    JointCoordinationContext,
    JointCoordinationProjector,
    projected_joint_action,
)
from src.control.joint_runtime import (
    DreamerJointIntentProvider,
    ProtectedJointCanaryConfig,
    ProtectedJointCanaryIntentProvider,
    ReadOnlyJointShadowIntentProvider,
)
from src.control.spatiotemporal_reservation import (
    ReservationConfig,
    SpatiotemporalReservationManager,
)
from src.phase.icv_request import ICVRequest


class _LatentUpdater:
    observation_dimension = 5
    action_dimension = 8
    latent_dimension = 3
    checkpoint_id = "world-model"
    action_key = "joint_action"

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, bool]] = []

    def reset(self) -> None:
        self.calls = []

    def step(
        self,
        observation: np.ndarray,
        mask: np.ndarray,
        action: np.ndarray,
        *,
        is_first: bool,
    ) -> np.ndarray:
        assert observation.shape == mask.shape == (5,)
        self.calls.append((action.copy(), is_first))
        return np.asarray(
            [len(self.calls), observation.sum(), action.sum()], np.float32
        )


class _Actor:
    action_dimension = 8
    latent_dimension = 3
    checkpoint_id = "actor"
    control_approved = True

    def __init__(self) -> None:
        self.call_count = 0
        self.continuity_masks: list[np.ndarray] = []
        self.continuity_actions: list[np.ndarray] = []

    def deterministic_action(self, **kwargs: object) -> np.ndarray:
        self.call_count += 1
        self.continuity_masks.append(
            np.asarray(kwargs["continuity_slot_mask"], np.float32).copy()
        )
        self.continuity_actions.append(
            np.asarray(kwargs["continuity_action"], np.float32).copy()
        )
        return np.asarray([0.8, 0.2, 0.5, 0.4, 0, 0, 0, 0], np.float32)


class _UnapprovedActor(_Actor):
    control_approved = False


def test_joint_runtime_is_causal_and_does_not_double_step_same_timestamp() -> None:
    updater = _LatentUpdater()
    actor = _Actor()
    provider = DreamerJointIntentProvider(
        latent_updater=updater,
        actor_backend=actor,
        config=JointCoordinationConfig(maximum_controlled_icvs=2),
        world_model_approved=True,
    )
    first_context = _context(0.0)

    first = provider.select(first_context)
    repeated = provider.select(first_context)

    assert first == repeated
    assert len(updater.calls) == 1
    assert actor.call_count == 1
    np.testing.assert_array_equal(updater.calls[0][0], np.zeros(8, np.float32))

    provider.record_executed(first_context, first)
    second_context = _context(0.2)
    provider.select(second_context)

    assert len(updater.calls) == 2
    assert actor.call_count == 2
    np.testing.assert_array_equal(actor.continuity_masks[0], np.zeros(2))
    np.testing.assert_array_equal(actor.continuity_masks[1], np.asarray([1.0, 0.0]))
    assert np.count_nonzero(updater.calls[1][0]) == 4
    audit = provider.audit()
    assert audit["posterior_step_count"] == 2
    assert audit["same_time_cache_hit_count"] == 1
    assert audit["committed_action_count"] == 1


def test_joint_runtime_fork_preserves_posterior_without_sharing_carry_state() -> None:
    updater = _LatentUpdater()
    provider = DreamerJointIntentProvider(
        latent_updater=updater,
        actor_backend=_Actor(),
        config=JointCoordinationConfig(maximum_controlled_icvs=2),
        world_model_approved=True,
    )
    first_context = _context(0.0)
    first = provider.select(first_context)
    provider.record_executed(first_context, first)

    branch = provider.fork()
    branch.select(_context(0.2))

    assert branch.latent_updater is not provider.latent_updater
    assert len(branch.latent_updater.calls) == 2
    assert len(provider.latent_updater.calls) == 1
    assert branch._last_committed_time == provider._last_committed_time == 0.0


def test_joint_shadow_executes_teacher_and_feeds_actual_action_to_rssm() -> None:
    config = JointCoordinationConfig(maximum_controlled_icvs=2)
    updater = _LatentUpdater()
    model = DreamerJointIntentProvider(
        latent_updater=updater,
        actor_backend=_Actor(),
        config=config,
        world_model_approved=True,
    )
    shadow = ReadOnlyJointShadowIntentProvider(
        model_provider=model,
        config=config,
    )
    shadow.bind_projector(
        JointCoordinationProjector(
            SpatiotemporalReservationManager(
                {"matrix": {}},
                ReservationConfig(traversal_seconds=config.traversal_seconds),
            ),
            config,
        )
    )
    first_context = _context(0.0)

    teacher_action = shadow.select(first_context)
    assert teacher_action.source.startswith("eta_fairness_joint_teacher")
    assert not teacher_action.source.startswith("dreamerv3")
    teacher_plan = shadow.projector.project(
        teacher_action,
        requests=first_context.requests,
        fixed_occupancies=first_context.fixed_occupancies,
    )
    executed = projected_joint_action(teacher_action, teacher_plan)
    shadow.record_executed(first_context, executed)
    shadow.select(_context(0.2))

    expected, _ = shadow.codec.encode(
        executed,
        slot_vehicle_ids=first_context.icv_slot_vehicle_ids,
        requests={request.vehicle_id: request for request in first_context.requests},
    )
    np.testing.assert_allclose(updater.calls[1][0], expected)
    audit = shadow.audit()
    assert audit["read_only_shadow"]
    assert audit["model_control_action_count"] == 0
    assert audit["sumo_command_count"] == 0
    assert audit["model_proposal_count"] == 2
    assert audit["model_projection_count"] == 2
    assert audit["executed_teacher_action_count"] == 1
    assert audit["hard_error_count"] == 0
    assert audit["actual_action_feedback_to_model"]
    assert shadow.latest_model_proposal is not None
    assert shadow.latest_model_proposal.simulation_time == 0.2
    actor_inputs = shadow.latest_model_actor_inputs
    assert actor_inputs is not None
    assert actor_inputs["latent"].shape == (3,)
    assert actor_inputs["continuity_action"].shape == (8,)


def test_joint_shadow_can_self_recur_actor_without_changing_rssm_feedback() -> None:
    config = JointCoordinationConfig(maximum_controlled_icvs=2)
    updater = _LatentUpdater()
    actor = _Actor()
    model = DreamerJointIntentProvider(
        latent_updater=updater,
        actor_backend=actor,
        config=config,
        world_model_approved=True,
    )
    shadow = ReadOnlyJointShadowIntentProvider(
        model_provider=model,
        config=config,
        self_recurrent_actor_continuity=True,
    )
    shadow.bind_projector(
        JointCoordinationProjector(
            SpatiotemporalReservationManager(
                {"matrix": {}},
                ReservationConfig(traversal_seconds=config.traversal_seconds),
            ),
            config,
        )
    )
    first_context = _context(0.0)
    teacher_action = shadow.select(first_context)
    teacher_plan = shadow.projector.project(
        teacher_action,
        requests=first_context.requests,
        fixed_occupancies=first_context.fixed_occupancies,
    )
    executed = projected_joint_action(teacher_action, teacher_plan)
    executed_values, _ = shadow.codec.encode(
        executed,
        slot_vehicle_ids=first_context.icv_slot_vehicle_ids,
        requests={request.vehicle_id: request for request in first_context.requests},
    )

    shadow.record_executed(first_context, executed)
    shadow.select(_context(0.2))

    # The RSSM remains causally aligned to the physical teacher trajectory.
    np.testing.assert_allclose(updater.calls[1][0], executed_values)
    # The Actor recurrence follows its own projected plan, not teacher forcing.
    assert not np.allclose(actor.continuity_actions[1], executed_values)
    audit = shadow.audit()
    assert audit["actual_action_feedback_to_rssm"]
    assert (
        audit["actor_continuity_feedback_source"]
        == "self_recurrent_model_hard_projection"
    )
    assert audit["model_continuity_commit_count"] == 1
    assert audit["model_continuity_fallback_count"] == 0


def test_protected_joint_canary_removes_unnecessary_delay_with_teacher_speed() -> None:
    config = JointCoordinationConfig(maximum_controlled_icvs=2)
    updater = _LatentUpdater()
    model = DreamerJointIntentProvider(
        latent_updater=updater,
        actor_backend=_UnapprovedActor(),
        config=config,
        world_model_approved=True,
        allow_shadow_checkpoint=True,
    )
    canary = ProtectedJointCanaryIntentProvider(
        model_provider=model,
        config=config,
        canary_config=ProtectedJointCanaryConfig(
            maximum_target_delay_vs_teacher_seconds=2.0
        ),
    )
    canary.bind_projector(_projector(config))
    context = _context(0.0)

    selected = canary.select(context)
    teacher_action = canary.teacher_provider.select(context)
    teacher_plan = canary.projector.project(
        teacher_action,
        requests=context.requests,
        fixed_occupancies=context.fixed_occupancies,
    )

    assert selected.source.startswith("dreamerv3_rs_joint_protected_timing")
    assert selected.intents[0].target_crossing_speed == (
        teacher_plan.passages[0].target_crossing_speed
    )
    executed_plan = canary.projector.project(
        selected,
        requests=context.requests,
        fixed_occupancies=context.fixed_occupancies,
    )
    canary.record_executed(
        context,
        projected_joint_action(selected, executed_plan),
    )
    audit = canary.audit()
    assert audit["model_timing_execution_count"] == 1
    assert audit["model_material_timing_execution_count"] == 0
    assert audit["model_executed_target_absolute_change_seconds"] == 0.0
    assert audit["teacher_fallback_count"] == 0
    assert audit["model_commit_count"] == 1
    assert audit["model_checkpoint_remains_unapproved"]
    assert audit["speed_control_source"] == "teacher_projected_feasible_speed"


def test_protected_joint_canary_accepts_delay_removed_by_hard_projection() -> None:
    config = JointCoordinationConfig(maximum_controlled_icvs=2)
    model = DreamerJointIntentProvider(
        latent_updater=_LatentUpdater(),
        actor_backend=_UnapprovedActor(),
        config=config,
        world_model_approved=True,
        allow_shadow_checkpoint=True,
    )
    discarded: list[bool] = []
    model.discard_pending_selection = lambda *, release_active_commitment: (
        discarded.append(release_active_commitment)
    )
    canary = ProtectedJointCanaryIntentProvider(
        model_provider=model,
        config=config,
    )
    canary.bind_projector(_projector(config))

    selected = canary.select(_context(0.0))

    assert selected.source.startswith("dreamerv3_rs_joint_protected_timing")
    assert canary.audit()["fallback_reason_counts"] == {}
    assert discarded == []


def test_protected_joint_canary_accepts_projected_equivalent_with_zero_bound() -> None:
    config = JointCoordinationConfig(maximum_controlled_icvs=2)
    updater = _LatentUpdater()
    model = DreamerJointIntentProvider(
        latent_updater=updater,
        actor_backend=_UnapprovedActor(),
        config=config,
        world_model_approved=True,
        allow_shadow_checkpoint=True,
    )
    canary = ProtectedJointCanaryIntentProvider(
        model_provider=model,
        config=config,
        canary_config=ProtectedJointCanaryConfig(
            maximum_target_time_difference_seconds=0.0
        ),
    )
    canary.bind_projector(_projector(config))
    context = _context(0.0)

    selected = canary.select(context)
    assert selected.source.startswith("dreamerv3_rs_joint_protected_timing")
    executed_plan = canary.projector.project(
        selected,
        requests=context.requests,
        fixed_occupancies=context.fixed_occupancies,
    )
    executed = projected_joint_action(selected, executed_plan)
    canary.record_executed(context, executed)
    canary.select(_context(0.2))

    expected, _ = model.codec.encode(
        executed,
        slot_vehicle_ids=context.icv_slot_vehicle_ids,
        requests={request.vehicle_id: request for request in context.requests},
    )
    np.testing.assert_allclose(updater.calls[1][0], expected)
    audit = canary.audit()
    assert audit["model_timing_execution_count"] == 2
    assert audit["teacher_fallback_count"] == 0
    assert audit["fallback_reason_counts"] == {}


def test_protected_joint_canary_keeps_rssm_causal_during_empty_scene() -> None:
    config = JointCoordinationConfig(maximum_controlled_icvs=2)
    updater = _LatentUpdater()
    model = DreamerJointIntentProvider(
        latent_updater=updater,
        actor_backend=_UnapprovedActor(),
        config=config,
        world_model_approved=True,
        allow_shadow_checkpoint=True,
    )
    canary = ProtectedJointCanaryIntentProvider(
        model_provider=model,
        config=config,
    )
    canary.bind_projector(_projector(config))
    empty = _empty_context(0.0)

    selected = canary.select(empty)
    canary.record_executed(empty, selected)
    canary.select(_context(0.2))

    assert len(updater.calls) == 2
    np.testing.assert_array_equal(updater.calls[1][0], np.zeros(8, np.float32))
    audit = canary.audit()
    assert audit["inactive_teacher_selection_count"] == 1
    assert audit["model_commit_count"] == 1


def _projector(config: JointCoordinationConfig) -> JointCoordinationProjector:
    return JointCoordinationProjector(
        SpatiotemporalReservationManager(
            {"matrix": {}},
            ReservationConfig(traversal_seconds=config.traversal_seconds),
        ),
        config,
    )


def _context(simulation_time: float) -> JointCoordinationContext:
    request = ICVRequest(
        vehicle_id="icv",
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="east_1",
        distance_to_stop_line=20.0,
        speed=8.0,
        request_time=0.0,
        waiting_time=0.0,
        estimated_arrival_time=simulation_time + 2.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )
    return JointCoordinationContext(
        simulation_time=simulation_time,
        requests=(request,),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(
            value=np.ones(5, np.float32),
            valid_mask=np.ones(5, np.float32),
        ),
        icv_slot_vehicle_ids=("icv", None),
    )


def _empty_context(simulation_time: float) -> JointCoordinationContext:
    return JointCoordinationContext(
        simulation_time=simulation_time,
        requests=(),
        vehicle_states=(),
        fixed_occupancies=(),
        previous_plan=None,
        scene_encoding=SimpleNamespace(
            value=np.ones(5, np.float32),
            valid_mask=np.ones(5, np.float32),
        ),
        icv_slot_vehicle_ids=(None, None),
    )
