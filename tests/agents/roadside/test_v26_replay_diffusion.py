from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from src.agents.roadside.joint_observation import (
    JointObservationConfig,
    JointSceneEncoder,
)
from src.agents.roadside.v26_replay import V26ReplayConfig, V26ReplayRecorder
from src.control.efss_residual import EarliestFeasibleSafeSlot, EFSSResult
from src.control.joint_coordination import (
    CoordinatedVehiclePassage,
    JointCoordinationAction,
    JointCoordinationContext,
    JointCoordinationPlan,
    VehiclePassageIntent,
)
from src.models.joint_diffusion_wm import JointPlanRiskSceneBuilder
from src.phase.icv_request import ICVRequest
from src.rewards.rs_reward import JOINT_RS_COMPONENTS


def test_v26_replay_records_causal_diffusion_conditions(tmp_path) -> None:
    encoder = JointSceneEncoder(
        JointObservationConfig(maximum_icvs=2, maximum_hdvs=2),
        junction_center=(0.0, 0.0),
    )
    builder = JointPlanRiskSceneBuilder(
        {
            "matrix": {
                "E_S": {"N_S": {"conflict": True}},
                "N_S": {"E_S": {"conflict": True}},
            }
        },
        maximum_agents=4,
        junction_center=(0.0, 0.0),
        planning_horizon_seconds=30.0,
    )
    recorder = V26ReplayRecorder(
        V26ReplayConfig(
            seed=7,
            scenario_id="test_v26_diffusion",
            curriculum_stage_id=3,
            icv_penetration=0.1,
            target_vehicles_per_hour=1400.0,
            planning_horizon_seconds=30.0,
            observation_control_zone_distance_m=100.0,
            observation_position_scale_m=100.0,
            maximum_icvs=2,
        ),
        scene_builder=builder,
    )

    for step in range(2):
        now = step * 0.2
        states = (
            _state("icv", "ICV", "E_S", "east", 25.0 - step, 0.0),
            _state("hdv", "HDV", "N_S", "north", 20.0 - step, 2.0),
        )
        request = _request(now)
        scene = encoder.encode(
            states,
            simulation_time=now,
            requests=(request,),
            icv_penetration=0.1,
        )
        context = JointCoordinationContext(
            simulation_time=now,
            requests=(request,),
            vehicle_states=states,
            fixed_occupancies=(),
            previous_plan=None,
            scene_encoding=scene,
            icv_slot_vehicle_ids=scene.icv_slot_vehicle_ids,
        )
        action, plan = _action_plan(now)
        efss = EFSSResult(
            now,
            (
                EarliestFeasibleSafeSlot(
                    "icv",
                    "E_S",
                    "east",
                    now + 3.0,
                    now + 8.0,
                    9.0,
                    now + 3.0,
                    False,
                ),
            ),
            (),
        )
        recorder.append_v26_decision(
            context=context,
            raw_residual_action=np.zeros(6, np.float32),
            efss_result=efss,
            projection_audit=SimpleNamespace(
                shield_intervention_count=0,
                transaction_result=SimpleNamespace(status="committed"),
            ),
            plan=plan,
            executed_action=action,
            passed_vehicle_ids=(),
            cumulative_collision_count=0,
            target_retime_seconds=0.0,
        )
    recorder.finalize(cumulative_collision_count=0)
    manifest = recorder.save(tmp_path)

    assert manifest is not None
    assert manifest["contains_diffusion_training_fields"] is True
    assert manifest["current_action_in_source_latent_count"] == 0
    assert manifest["maximum_agents"] == 4
    assert (
        manifest["schema_version"]
        == "roadside_v38_efss_residual_replay_v30_native_yield_commit_transaction"
    )
    assert manifest["observation_control_zone_distance_m"] == 100.0
    assert manifest["observation_position_scale_m"] == 100.0
    assert manifest["execution_dynamics_contract"] == {
        "symmetric_roadside_perception": (
            "icv_and_hdv_observed_to_100m_with_spawn_strictly_outside_control_zone"
        ),
        "hdv_yield_prepare_commit": (
            "yield_label_prepares_order_but_commit_requires_unlabelled_st_pet_plus_live_safety"
        ),
        "pending_hdv_response_motion_rollback": (
            "track_hdv_first_safe_slot_until_every_conditional_yield_response_commits"
        ),
        "pending_hdv_response_native_yield_buffer": (
            "bounded_by_latest_rolling_arrival_and_visible_to_sumo_row_model"
        ),
        "natural_hdv_clearance_response_handshake": (
            "response_required_only_below_reviewed_pet_while_hard_and_live_gates_remain"
        ),
        "invariant_hdv_precedence_transaction": (
            "topology_proved_icv_first_order_is_immutable_while_live_hard_gates_hold"
        ),
        "invariant_native_yield_execution": (
            "exact_static_row_pair_requires_comfortable_stop_or_observed_native_braking"
        ),
        "invariant_native_yield_leader_guard": (
            "safe_moving_longitudinal_leader_allowed_but_minimum_gap_remains_hard"
        ),
        "efss_trajectory_feasible_baseline": (
            "reservation_safe_smooth_arrival_time_with_kinematic_speed_preference"
        ),
        "efss_physical_time_lower_bound": (
            "speed_limited_maximum_acceleration_tmin_not_constant_speed_eta"
        ),
        "stopped_stopline_restart": (
            "stationary_hold_prefix_then_bounded_quintic_release"
        ),
        "conflict_profile_dependency_atomicity": (
            "rollback_unclosed_controlled_predecessor_before_irreversible_boundary"
        ),
        "conflict_profile_approach_tracking": (
            "prepared_transactional_profile_from_upstream_commitment_only_for_override"
        ),
        "conflict_profile_feasible_speed_search": (
            "full_physical_speed_range_minimizes_clearance_time_at_the_required_pet"
        ),
        "pair_specific_conflict_profile_pet": (
            "transactionally_bound_exact_predecessor_pair_only_global_margin_for_all_others"
        ),
        "slot_delay_countdown": (
            "earliest_observed_efss_reference_plus_current_absolute_delay_residual"
        ),
        "unverified_native_fallback_recovery": (
            "stopped_before_line_reacquire_after_cooldown"
        ),
        "moving_irreversible_fallback": "sumo_native_until_entry_or_clearance",
        "recoverable_hdv_conflict_fallback": (
            "controlled_discrete_braking_to_stopline_hold"
        ),
        "recoverable_locked_startup_revalidation": (
            "same_tick_retime_or_revoke_before_grant_audit"
        ),
        "service_debt_commitment_boundary": (
            "unresolved_older_conflict_blocks_irreversible_latch"
        ),
        "service_debt_rollback_boundary": ("near_stop_envelope_hold_far_approach_roll"),
        "residual_trajectory_tracking": (
            "current_transactional_plan_before_conflict_profile_commitment"
        ),
        "terminal_speed_time_coupling": (
            "quintic_when_exact_else_jerk_limited_cubic_endpoint_tracking"
        ),
    }
    with np.load(tmp_path / "roadside_v26_replay.npz", allow_pickle=False) as data:
        assert data["joint_plan_embedding"].shape == (2, 128)
        assert data["joint_plan_embedding"].dtype == np.float16
        assert data["source_agent_condition"].shape == (2, 4, 27)
        assert data["source_agent_mask"].dtype == np.uint8
        assert data["source_collision_pair_mask"].dtype == np.uint8
        assert data["source_agent_ids"][0].tolist() == ["icv", "", "hdv", ""]
        assert data["previous_joint_action"][0].sum() == 0.0
    written = json.loads(
        (tmp_path / "roadside_v26_replay_manifest.json").read_text(encoding="utf-8")
    )
    assert written["action_alignment"]["source_latent"].endswith(
        "previous_joint_action_t_minus_1)"
    )


def test_v26_replay_credits_post_episode_pet_to_last_active_action() -> None:
    recorder = V26ReplayRecorder(
        V26ReplayConfig(
            seed=42,
            scenario_id="post_episode_credit",
            curriculum_stage_id=1,
            icv_penetration=0.1,
            target_vehicles_per_hour=400.0,
            planning_horizon_seconds=30.0,
            observation_control_zone_distance_m=100.0,
            observation_position_scale_m=100.0,
            maximum_icvs=2,
        )
    )
    safety_index = JOINT_RS_COMPONENTS.index("safety")

    def row(simulation_time: float, vehicle_id: str) -> dict[str, object]:
        return {
            "simulation_time": np.float32(simulation_time),
            "source_icv_slot_ids": np.asarray([vehicle_id, ""], dtype="<U32"),
            "joint_action_mask": np.asarray([1.0, 0.0], np.float32),
            "reward_components": np.zeros(len(JOINT_RS_COMPONENTS), np.float32),
            "effective_reward_weights": np.asarray(
                [6.0, 0.5, 8.0, 0.5], np.float32
            ),
            "reward": np.float32(0.0),
            "model_reward": np.float32(0.0),
        }

    recorder.rows = [row(1.0, "icv_1"), row(2.0, "icv_1"), row(3.0, "icv_2")]
    recorder.finalize(
        terminal_failure_code="surrogate_safety_critical_icv_conflict",
        post_episode_safety_events=(
            {
                "classification": "control_relevant",
                "measure_time": 5.0,
                "icv_ids": ["icv_1"],
            },
        ),
    )

    raw_penalty = -recorder.reward_calculator.config.predicted_collision_penalty
    weighted_penalty = raw_penalty * 8.0
    assert recorder.rows[0]["reward_components"][safety_index] == 0.0
    assert recorder.rows[1]["reward_components"][safety_index] == raw_penalty
    assert recorder.rows[1]["reward"] == weighted_penalty
    assert recorder.rows[1]["model_reward"] == weighted_penalty
    assert recorder.rows[2]["reward_components"][safety_index] == 0.0
    assert recorder.post_episode_safety_credit_event_count == 1
    assert recorder.post_episode_safety_credit_row_count == 1
    assert recorder.post_episode_safety_credit_unattributed_event_count == 0


def _request(now: float) -> ICVRequest:
    return ICVRequest(
        vehicle_id="icv",
        movement_id="E_S",
        approach="E",
        turn="S",
        lane_id="east",
        distance_to_stop_line=25.0,
        speed=8.0,
        request_time=now,
        waiting_time=0.0,
        estimated_arrival_time=now + 3.0,
        downstream_available=True,
        inside_conflict_zone=False,
    )


def _action_plan(
    now: float,
) -> tuple[JointCoordinationAction, JointCoordinationPlan]:
    action = JointCoordinationAction(
        now,
        (VehiclePassageIntent("icv", 0.9, now + 3.0, 9.0, 0.5),),
        "test_v26_residual",
    )
    passage = CoordinatedVehiclePassage(
        vehicle_id="icv",
        movement_id="E_S",
        lane_id="east",
        target_stopline_time=now + 3.0,
        target_crossing_speed=9.0,
        earliest_arrival_time=now + 2.8,
        latest_no_stop_arrival_time=now + 3.5,
        requires_stop=False,
        priority=0.9,
        projection_delay_seconds=0.0,
    )
    return action, JointCoordinationPlan(
        simulation_time=now,
        passages=(passage,),
        rejected_vehicle_ids=(),
        conflict_schedule=(),
        all_hard_constraints_satisfied=True,
        no_stop_vehicle_count=1,
        source="test_v26_transaction",
    )


def _state(
    vehicle_id: str,
    vehicle_type: str,
    movement_id: str,
    lane_id: str,
    x: float,
    y: float,
) -> SimpleNamespace:
    return SimpleNamespace(
        vehicle_id=vehicle_id,
        vehicle_type=vehicle_type,
        movement_id=movement_id,
        lane_id=lane_id,
        distance_to_stop_line=max(0.0, x),
        speed=8.0,
        acceleration=0.0,
        waiting_time=0.0,
        inside_target_junction=False,
        downstream_available=True,
        x=x,
        y=y,
    )
