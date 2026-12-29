from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import AbstractSet, Mapping, Sequence

import numpy as np

from src.control.efss_residual import (
    EFSSResult,
    ResidualCoordinationAction,
    ResidualVehicleIntent,
)


V39_PARAMETER_COMPATIBLE_PREDECESSOR_SEMANTICS = (
    "v39_model_driven_time_conditioned_feasible_residual_soft_hdv_risk_v11",
    "v39_atomic_internal_geometry_non_crossing_approach_tracking_v12",
    "v39_vehicle_specific_physical_feasible_speed_set_v13",
    "v39_stopped_restart_feasible_speed_contract_v14",
    "v39_option_delay_credit_desaturated_actor_v15",
    "v39_curvature_feasible_entry_speed_v16",
    "v39_two_stage_provisional_transaction_reservation_v17",
    "v39_stoppable_free_flow_provisional_transaction_reservation_v18",
    "v39_atomic_jerk_limited_s_curve_transaction_reservation_v19",
    "v39_conflict_point_hdv_atomic_s_curve_reservation_v20",
    "v39_two_transition_s_curve_transaction_reservation_v21",
    "v39_s_curve_efss_atomic_profile_approach_v22",
    "v39_actor_residual_native_hdv_entry_ordered_profile_v23",
    "v39_bidirectional_sumo_priority_residual_coordination_v24",
    "v39_static_network_priority_conflict_point_residual_coordination_v25",
    "v39_atomic_no_regret_hdv_handoff_lane_speed_residual_coordination_v26",
    "v39_arrival_profile_release_atomic_residual_coordination_v27",
    "v39_zero_centered_feasible_residual_coordination_v28",
    "v39_executable_efss_residual_coordination_v29",
    "v39_local_atomic_provisional_replan_residual_coordination_v30",
    "v39_attributed_active_conflict_ttc_residual_coordination_v31",
    "v39_persistent_atomic_reservation_commitment_residual_coordination_v32",
    "v39_exact_s_curve_recovery_persistent_residual_coordination_v33",
    "v39_exact_sumo_yield_precedence_s_curve_residual_coordination_v34",
    "v39_joint_jerk_feasible_set_residual_coordination_v35",
    "v39_jerk_continuous_joint_feasible_set_residual_coordination_v36",
    "v39_pair_scoped_internal_profile_safe_residual_coordination_v37",
    "v39_pair_scoped_quantized_restart_safe_residual_coordination_v38",
    "v39_discrete_entry_authority_continuity_safe_residual_coordination_v39",
    "v40_close_stop_cycle_efficient_profile_residual_coordination_v40",
    "v41_viability_bound_close_stop_residual_coordination_v41",
    "v42_atomic_icv_pair_viability_close_stop_residual_coordination_v42",
    "v43_bidirectional_profile_dependency_residual_coordination_v43",
    "v46_atomic_profile_lock_physical_speed_cap_residual_coordination_v46",
    "v48_atomic_actor_order_decoding_residual_coordination_v48",
    "v49_native_authority_internal_occupancy_residual_coordination_v49",
    "v50_atomic_same_stream_dynamic_gap_residual_coordination_v50",
    "v51_conflict_profile_complete_feasible_set_residual_coordination_v51",
    "v52_sumo_upstream_lane_resolved_feasible_set_residual_coordination_v52",
    "v53_pair_local_upstream_lane_feasible_set_residual_coordination_v53",
    "v54_atomic_external_provisional_retirement_residual_coordination_v54",
    "v55_external_anchor_nonblocking_atomic_residual_coordination_v55",
    "v56_provenance_complete_anchor_nonblocking_residual_coordination_v56",
    "v57_priority_gap_separated_atomic_residual_coordination_v57",
    "v58_merge_gap_priority_separated_atomic_residual_coordination_v58",
    "v59_sumo_upstream_hdv_merge_geometry_atomic_residual_coordination_v59",
    "v60_natural_merge_order_atomic_residual_coordination_v60",
    "v61_verified_open_gap_capture_atomic_residual_coordination_v61",
    "v62_bound_profile_transaction_lock_atomic_residual_coordination_v62",
    "v63_successor_pet_merge_transaction_atomic_residual_coordination_v63",
    "v64_shield_abort_verified_gap_transaction_residual_coordination_v64",
    "v65_reversible_commitment_revalidation_residual_coordination_v65",
    "v66_atomic_resolved_native_gap_residual_coordination_v66",
    "v67_atomic_released_cohort_residual_coordination_v67",
    "v68_physical_commit_boundary_residual_coordination_v68",
    "v69_overlap_scoped_atomic_cohort_residual_coordination_v69",
    "v70_physical_commit_boundary_ablation_residual_coordination_v70",
    "v71_v66_stable_training_residual_coordination_v71",
    "v72_transaction_ready_native_yield_continuity_residual_coordination_v72",
    "v73_near_commitment_temporal_merge_residual_coordination_v73",
    "v74_conflict_required_native_handoff_residual_coordination_v74",
    "v75_atomic_rollback_merge_safe_residual_coordination_v75",
    "v76_learned_icv_authority_atomic_residual_coordination_v76",
    "v77_continuous_route_alignment_learned_residual_coordination_v77",
    "v78_composite_curvature_envelope_learned_residual_coordination_v78",
    "v79_atomic_stopped_restart_gap_transaction_learned_residual_coordination_v79",
    "v80_explicit_open_stopped_foe_transaction_learned_residual_coordination_v80",
    "v81_atomic_explicit_open_entry_authority_learned_residual_coordination_v81",
    "v82_explicit_open_soft_hdv_gap_learned_residual_coordination_v82",
    # v92 changes only closed-loop trajectory binding/lock timing.  The
    # four-field feasible residual action still has identical meaning, so v91
    # policy parameters are valid initialization weights.  Replay remains
    # isolated by its exact control_semantics manifest check.
    "v91_persistent_measured_internal_clearance_learned_coordination_v91",
    "v92_atomic_profile_viability_lock_learned_coordination_v92",
    "v93_bounded_hdv_yield_response_transaction_learned_coordination_v93",
    "v94_precommit_exact_profile_native_wait_transaction_learned_coordination_v94",
    "v95_rollback_service_claim_atomic_replan_learned_coordination_v95",
    "v96_transaction_dependency_service_claim_learned_coordination_v96",
    "v97_atomic_profile_start_verified_hdv_response_learned_coordination_v97",
    "v98_monotonic_internal_priority_commit_learned_coordination_v98",
    "v99_bounded_native_gap_capture_learned_coordination_v99",
    "v100_pet_gated_bounded_native_capture_learned_coordination_v100",
    "v101_explicit_open_monotonic_native_capture_learned_coordination_v101",
    # v103 changes only the lifecycle of an already decoded, feasible option:
    # a service-debt replan is latched after its first successful replacement
    # instead of reopening the same absolute slot on every control tick.  The
    # observation and four-field Actor parameterization remain unchanged.
    "v102_quantized_atomic_internal_profile_learned_coordination_v102",
    # v104 discretizes only the scheduling rank decoded from the existing
    # continuous priority field. Network dimensions and parameter meanings are
    # unchanged, so v103 weights remain a valid initialization.
    "v103_one_shot_wait_replan_atomic_profile_learned_coordination_v103",
    # v105 changes only reservation/service lifecycle after a safety-driven
    # rollback.  The observation and four-field Actor action keep exactly the
    # v104 meaning, so the verified v104 parameters remain valid.
    "v104_priority_quantized_one_shot_wait_replan_learned_coordination_v104",
    # v106 adds a pair-local executor barrier for the single braking sample in
    # which a safety-rollback service claimant has no feasible restart
    # trajectory. Observation and Actor parameterization remain unchanged.
    "v105_rollback_deadline_no_stop_continuity_learned_coordination_v105",
    # v107 changes only deterministic feasible-set projection: a fixed future
    # ICV may be encoded as a successor when an exact lane/PET-verified gap is
    # available. The Actor observation and four residual fields are unchanged.
    "v106_work_conserving_service_recovery_learned_coordination_v106",
    # v108 changes only the deterministic close-arrival ordering baseline.
    # Existing Actor parameters remain valid and may still override native ICV
    # priority when their decoded advantage clears the configured margin.
    "v107_bidirectional_fixed_icv_gap_insertion_learned_coordination_v107",
    # v109 separates a fresh forecast-driven rollback marker from matured
    # service debt.  It changes no observation or Actor action field.
    "v108_native_priority_residual_icv_tie_break_learned_coordination_v108",
    # v110 changes only the executor proof required before suppressing SUMO
    # priority braking. Predicted HDV gaps remain observations, not authority.
    "v109_aged_rollback_native_priority_tie_break_learned_coordination_v109",
    # v111 narrows the v110 execution guard to imminent, still-moving HDVs
    # without verified response evidence. Actor inputs and outputs are stable.
    "v110_verified_all_hdv_handoff_priority_override_learned_coordination_v110",
    # v112 changes only deterministic lifecycle ordering after repeated
    # forecast invalidations. One physically unblocked rolling ICV may use its
    # gap before a stopped, non-executable claimant; Actor fields are unchanged.
    "v111_imminent_unverified_hdv_priority_guard_learned_coordination_v111",
    # v113 changes only executor ownership for an already decoded conflict
    # profile. Its predecessor/successor transaction now remains roadside-owned
    # for the full approach instead of being ignored by tick-local SUMO
    # arbitration. Observation and Actor action fields remain unchanged.
    "v112_bounded_work_conserving_service_claim_learned_coordination_v112",
    # v114 changes only the deterministic close-arrival tie projection: one
    # learned priority quantization step is now sufficient to override the
    # native turn hierarchy. The Actor representation remains unchanged.
    "v113_atomic_conflict_profile_execution_ownership_learned_coordination_v113",
    # v115 narrows profile execution ownership to the physical capture
    # boundary of a two-sided gap. Far-field approach ticks remain native;
    # observation and Actor action fields are unchanged.
    "v114_quantized_actor_native_icv_tie_override_learned_coordination_v114",
    # v116 makes only two-sided narrow-gap profiles continuously executable;
    # one-sided advisory profiles may still use native longitudinal progress.
    # Actor inputs and outputs are unchanged.
    "v115_late_bound_narrow_gap_execution_ownership_learned_coordination_v115",
    # v117 adds a shared near-line physical order lock and removes a redundant
    # lane-specific replan after a dependency-free slot is already open.
    # Observation and Actor action fields remain unchanged.
    "v116_two_sided_conflict_profile_execution_ownership_learned_coordination_v116",
    # v118 atomically revalidates SUMO's measured final entry lane for an open,
    # dependency-free passage before falling back to native lane execution.
    # Actor inputs and outputs remain unchanged.
    "v117_physical_order_lock_open_lane_handoff_learned_coordination_v117",
    # v119 latches the already-safe open-slot lane fallback as a no-regret
    # ownership transfer through the junction. This removes the next-tick
    # passage rebuild without changing observations or Actor action fields.
    "v118_atomic_open_slot_measured_lane_rebind_learned_coordination_v118",
    # v120 makes that already-safe open-slot ownership transfer monotonic.
    # Later ICV arrivals remain hard occupancies for SUMO instead of causing
    # a near-line Actor reacquisition; Actor inputs/outputs are unchanged.
    "v119_persistent_open_slot_lane_ownership_handoff_learned_coordination_v119",
    # v121 atomically ends learned/native owner chattering after the first
    # emergency-level braking transition and publishes that ICV as a hard
    # native occupancy. Safety gates and Actor fields remain unchanged.
    "v120_monotonic_open_slot_lane_ownership_handoff_learned_coordination_v120",
    # v122 requires a second emergency-level learned/native transition in a
    # bounded interval before that atomic handoff. An isolated SUMO brake no
    # longer abandons roadside control; Actor inputs/outputs are unchanged.
    "v121_emergency_chatter_atomic_native_handoff_learned_coordination_v121",
    # v123 requires those repeated transitions to occur at a dynamically
    # material speed. Low-speed stop-line yielding remains roadside-owned and
    # cannot phase-shift later traffic; Actor fields are unchanged.
    "v122_repeated_emergency_chatter_atomic_native_handoff_learned_coordination_v122",
    # v124 adds a bounded kinetic-progress precedence edge for close ICV ties.
    # It changes only ST-graph ordering before the unchanged hard-window,
    # trajectory, TTC, and PET checks; Actor inputs/outputs are unchanged.
    "v123_material_speed_repeated_chatter_handoff_learned_coordination_v123",
    # v125 keeps an ICV roadside-owned while another accepted ICV transaction
    # depends on it as a temporal predecessor. This closes a plan/execution
    # lifecycle gap without changing the Actor schema or safety thresholds.
    "v124_kinetic_progress_precedence_learned_coordination_v124",
    # v127 narrows approach continuity to a predecessor that both has a live,
    # validated priority override and has an accepted ICV successor. Every
    # tick is revalidated; Actor fields and safety thresholds are unchanged.
    "v126_validated_approach_priority_continuity_learned_coordination_v126",
    # v128 corrects SUMO next-link tuple decoding and removes only a reversible
    # ICV hidden behind an unreliable same-lane internal queue head from the
    # current feasible set. Actor observations/actions and safety floors stay
    # unchanged.
    "v127_validated_dependency_continuity_learned_coordination_v127",
    # v129 makes queue deferral an isolated reversible removal. Existing
    # reachable cross-stream passages keep their safe timing instead of being
    # rolled back with the blocked follower.
    "v128_queue_causal_reachable_service_learned_coordination_v128",
    # v130 resolves repeated execution-owner chatter according to physical
    # viability. A clean near-term slot remains continuously roadside-owned;
    # only a materially stale slot uses the atomic native handoff. Actor
    # observations/actions and all TTC/PET thresholds remain unchanged.
    "v129_isolated_queue_causal_deferral_learned_coordination_v129",
    # v131 makes the work-conserving bypass token renewable after the active
    # contender clears, with a hard cumulative cap per stalled claimant. This
    # removes lifecycle-long idle reservations without permitting unbounded
    # starvation; Actor fields and safety thresholds are unchanged.
    "v130_viability_aware_chatter_continuity_learned_coordination_v130",
    # v132 distinguishes one transient rollback from repeated service failure
    # in the bounded work-conserving selector. A newly blocked, still-rolling
    # Actor-preferred ICV remains eligible; the per-claimant bypass cap and all
    # physical safety checks remain unchanged.
    "v131_renewable_bounded_work_conserving_learned_coordination_v131",
    # v133 keeps the ST lane lock by default but temporarily restores SUMO's
    # safety-checked lane choice for a repeatedly rolled-back stopped ICV when
    # a same-movement ICV approaches a verified parallel entry. Lane changes
    # are still transactionally rebound/replanned; Actor and safety fields are
    # unchanged.
    "v132_transient_rollback_work_conserving_learned_coordination_v132",
    # v134 requires a material measured EFSS delay before a repeatedly
    # rolled-back service claim may be bypassed. This separates true external
    # blockage from ordinary short scheduling delay while retaining v133's
    # verified parallel-lane escape; Actor and safety fields are unchanged.
    "v133_stalled_parallel_lane_choice_learned_coordination_v133",
    # v135 permits a work-conserving bypass only when an independent physical
    # detector verifies a moving same-movement ICV queued behind the stopped
    # claimant at a mapped multi-lane entry. Short isolated stops cannot
    # reorder the next service wave; Actor and safety fields are unchanged.
    "v134_verified_stall_bypass_learned_coordination_v134",
    # v136 captures a SUMO-explicitly-open native gap only when the learned
    # decoder itself has materially delayed the projection. Natural travel
    # time and retained anchors cannot trigger it. Reversible conflicting
    # locks are replanned; committed/irreversible crossings remain hard.
    "v135_parallel_queue_evidence_learned_coordination_v135",
    # v137 restricts that handoff to a still-rolling ICV. Once an approach is
    # already slow, learned coordination retains ownership so native capture
    # cannot discard its downstream service order. Safety gates are unchanged.
    "v136_true_decoder_delay_capture_learned_coordination_v136",
    # v138 scopes native-gap capture, stalled parallel-lane recovery, and
    # bounded bypass by the configured mixed-traffic certification boundary.
    "v137_rolling_decoder_delay_capture_learned_coordination_v137",
    # v139 retains those recovery paths while a material HDV population can
    # create exogenous blockage, but extreme ICV-dominant cohorts keep the
    # joint reservation intact. Actor fields and safety gates remain fixed.
    "v138_hdv_majority_scoped_recovery_learned_coordination_v138",
    # v140 latches a high-penetration episode to the zero-residual EFSS
    # scheduler only after measured transaction-lock churn crosses a fixed
    # execution bound. The learned path remains default; safety is unchanged.
    "v139_extreme_icv_scoped_recovery_learned_coordination_v139",
    # v141 defers longitudinal profile execution while an exact same-stream
    # HDV leader makes the open-road curve physically unexecutable. SUMO owns
    # car-following/lane choice for that reversible tick; ST order stays live.
    "v140_churn_guarded_extreme_icv_learned_coordination_v140",
    # v142 limits the same-stream handoff/replan path to p10, where isolated
    # ICVs otherwise inherit an unexecutable open-road curve through an HDV
    # leader. Denser ICV cohorts retain v140's joint queue execution.
    "v141_same_stream_leader_executable_coordination_v141",
)
V39_CONTROL_SEMANTICS = "v142_low_pen_same_stream_handoff_coordination_v142"
V39_ACTION_SCHEMA = "v39_slot_service_priority_joint_feasible_residual_v4"
V39_ACTION_FIELDS = (
    "service_score",
    "priority_score",
    "slot_delay_fraction",
    "speed_reduction_fraction",
)
V39_SERVICE_PRIORITY_QUANTIZATION_STEP = 0.02


@dataclass(frozen=True)
class V39ActionConfig:
    maximum_icvs: int = 32
    service_threshold: float = 0.5
    maximum_slot_delay_seconds: float = 8.0
    # Ten m/s keeps enough residual range for risk-specific speed adjustment;
    # the zero-residual EFSS baseline already enforces physical turn curvature.
    maximum_speed_reduction_mps: float = 10.0
    minimum_entry_speed_mps: float = 0.5
    # Scheduling is discrete even though the Actor emits a continuous score.
    # Fifty-one ranks are more than the 32 controlled slots and prevent
    # numerical initialization noise around 0.5 from becoming a hard order.
    service_priority_quantization_step: float = (
        V39_SERVICE_PRIORITY_QUANTIZATION_STEP
    )

    def __post_init__(self) -> None:
        if self.maximum_icvs <= 0:
            raise ValueError("v39 maximum_icvs must be positive.")
        if not 0.0 < self.service_threshold < 1.0:
            raise ValueError("v39 service threshold must be in (0, 1).")
        if (
            min(
                self.maximum_slot_delay_seconds,
                self.maximum_speed_reduction_mps,
                self.minimum_entry_speed_mps,
            )
            <= 0.0
        ):
            raise ValueError("v39 residual bounds must be positive.")
        priority_step = float(self.service_priority_quantization_step)
        priority_levels = round(1.0 / priority_step) if priority_step > 0.0 else 0
        if (
            not math.isfinite(priority_step)
            or not 0.0 < priority_step <= 1.0
            or priority_levels <= 0
            or not math.isclose(
                priority_levels * priority_step, 1.0, abs_tol=1.0e-9
            )
        ):
            raise ValueError(
                "v39 service-priority quantization must evenly divide [0, 1]."
            )

    @property
    def fields_per_icv(self) -> int:
        return len(V39_ACTION_FIELDS)

    @property
    def action_dimension(self) -> int:
        return self.maximum_icvs * self.fields_per_icv


@dataclass(frozen=True)
class V39DecodedAction:
    raw_action: np.ndarray
    model_action: np.ndarray
    active_slot_mask: np.ndarray
    selected_slot_mask: np.ndarray
    residual_action: ResidualCoordinationAction
    service_scores: Mapping[str, float]
    speed_reduction_fractions: Mapping[str, float]

    def __post_init__(self) -> None:
        raw = np.asarray(self.raw_action)
        model = np.asarray(self.model_action)
        active = np.asarray(self.active_slot_mask)
        selected = np.asarray(self.selected_slot_mask)
        if (
            raw.ndim != 1
            or model.shape != raw.shape
            or active.ndim != 1
            or selected.shape != active.shape
        ):
            raise ValueError("v39 decoded action shapes are invalid.")
        if raw.size != active.size * len(V39_ACTION_FIELDS):
            raise ValueError("v39 decoded action dimension is invalid.")
        if not all(
            np.isfinite(value).all() for value in (raw, model, active, selected)
        ):
            raise ValueError("v39 decoded action contains NaN or Inf.")
        if np.any(selected > active + 1.0e-9):
            raise ValueError("v39 selected mask exceeds its active mask.")
        if not all(
            math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0
            for value in self.speed_reduction_fractions.values()
        ):
            raise ValueError("v39 speed residual fractions are invalid.")
        if not set(self.speed_reduction_fractions).issubset(self.service_scores):
            raise ValueError("v39 speed residual mapping contains an unknown vehicle.")


class V39FeasibleResidualCodec:
    """Decode bounded model actions before atomic feasible-order scheduling."""

    def __init__(self, config: V39ActionConfig | None = None) -> None:
        self.config = config or V39ActionConfig()

    @property
    def action_dimension(self) -> int:
        return self.config.action_dimension

    def decode(
        self,
        action: np.ndarray,
        *,
        slot_vehicle_ids: Sequence[str | None],
        efss_result: EFSSResult,
        simulation_time: float,
        source: str,
        required_vehicle_ids: AbstractSet[str] = frozenset(),
        force_earliest_vehicle_ids: AbstractSet[str] = frozenset(),
    ) -> V39DecodedAction:
        now = float(simulation_time)
        if not math.isfinite(now) or now < 0.0:
            raise ValueError("v39 action time must be finite and non-negative.")
        if len(slot_vehicle_ids) != self.config.maximum_icvs:
            raise ValueError("v39 slot mapping has an invalid length.")
        if len({item for item in slot_vehicle_ids if item is not None}) != sum(
            item is not None for item in slot_vehicle_ids
        ):
            raise ValueError("v39 slot mapping contains duplicate vehicles.")
        raw = np.asarray(action, np.float32).reshape(-1)
        if raw.shape != (self.action_dimension,):
            raise ValueError("v39 action has an invalid dimension.")
        if not np.isfinite(raw).all():
            raise ValueError("v39 action contains NaN or Inf.")
        bounded = np.clip(raw, 0.0, 1.0)
        rows = bounded.reshape(self.config.maximum_icvs, len(V39_ACTION_FIELDS))
        model_rows = rows.copy()
        efss_by_id = efss_result.by_vehicle_id()
        active_mask = np.zeros(self.config.maximum_icvs, np.float32)
        selected_mask = np.zeros(self.config.maximum_icvs, np.float32)
        intents: list[ResidualVehicleIntent] = []
        service_scores: dict[str, float] = {}
        speed_reduction_fractions: dict[str, float] = {}
        for slot_index, vehicle_id in enumerate(slot_vehicle_ids):
            if vehicle_id is None:
                continue
            baseline = efss_by_id.get(vehicle_id)
            if baseline is None:
                continue
            active_mask[slot_index] = 1.0
            service, priority, delay_fraction, speed_fraction = (
                float(value) for value in rows[slot_index]
            )
            service_scores[vehicle_id] = service
            priority = quantize_v39_service_priority(
                priority,
                step=self.config.service_priority_quantization_step,
            )
            # Replay and imagination must see the same finite scheduling rank
            # as the controller. Keep the continuous proposal separately for
            # audit, without teaching the World Model that within-bin jitter
            # is a distinct intervention.
            model_rows[slot_index, 1] = priority
            if (
                service + 1.0e-9 < self.config.service_threshold
                and vehicle_id not in required_vehicle_ids
            ):
                continue
            selected_mask[slot_index] = 1.0
            speed_reduction_fractions[vehicle_id] = speed_fraction
            available_delay = min(
                self.config.maximum_slot_delay_seconds,
                max(0.0, baseline.latest_entry_time - baseline.earliest_entry_time),
            )
            # A stopped request that has exceeded the service-protection age
            # remains an Actor decision for service and speed, but its
            # residual delay cannot be used to perpetuate starvation.  The
            # ST-Graph still inserts any physically required conflict gap.
            delay = (
                0.0
                if vehicle_id in force_earliest_vehicle_ids
                else delay_fraction * available_delay
            )
            speed_reduction = speed_fraction * self.config.maximum_speed_reduction_mps
            target_speed = max(
                self.config.minimum_entry_speed_mps,
                baseline.baseline_entry_speed_mps - speed_reduction,
            )
            intents.append(
                ResidualVehicleIntent(
                    vehicle_id=vehicle_id,
                    service_priority=priority,
                    slot_delay_seconds=delay,
                    speed_residual_mps=(
                        target_speed - baseline.baseline_entry_speed_mps
                    ),
                    target_entry_time=baseline.earliest_entry_time + delay,
                    target_entry_speed_mps=target_speed,
                )
            )
        return V39DecodedAction(
            raw_action=bounded,
            model_action=model_rows.reshape(-1),
            active_slot_mask=active_mask,
            selected_slot_mask=selected_mask,
            residual_action=ResidualCoordinationAction(
                simulation_time=now,
                intents=tuple(intents),
                source=source,
            ),
            service_scores=service_scores,
            speed_reduction_fractions=speed_reduction_fractions,
        )

    def executed_vector(
        self,
        decoded: V39DecodedAction,
        *,
        committed_vehicle_ids: Sequence[str],
        slot_vehicle_ids: Sequence[str | None],
    ) -> np.ndarray:
        """Return an audit vector; it is never used as an Actor target."""

        committed = {str(value) for value in committed_vehicle_ids}
        rows = np.asarray(decoded.model_action, np.float32).reshape(
            self.config.maximum_icvs, len(V39_ACTION_FIELDS)
        )
        output = np.zeros_like(rows)
        for slot_index, vehicle_id in enumerate(slot_vehicle_ids):
            if vehicle_id is not None and vehicle_id in committed:
                output[slot_index] = rows[slot_index]
        return output.reshape(-1)


def quantize_v39_service_priority(value: float, *, step: float) -> float:
    """Decode a continuous score into a stable finite scheduling rank."""

    priority = float(value)
    resolution = float(step)
    if (
        not math.isfinite(priority)
        or not 0.0 <= priority <= 1.0
        or not math.isfinite(resolution)
        or resolution <= 0.0
    ):
        raise ValueError("v39 priority quantization inputs are invalid.")
    rank = math.floor(priority / resolution + 0.5 + 1.0e-12)
    return min(1.0, max(0.0, rank * resolution))


def retain_feasible_actor_slots(
    action: ResidualCoordinationAction,
    *,
    previous_passages: Mapping[str, object],
    efss_result: EFSSResult,
    simulation_time: float,
) -> tuple[ResidualCoordinationAction, int]:
    """Keep a selected Actor slot absolute until cancellation or infeasibility.

    Re-decoding the same residual every control tick must not shift its target
    forward forever. This is transaction continuity, not schedule repair: the
    original Actor time and speed are retained exactly, and an infeasible old
    slot is discarded instead of being moved by the environment.
    """

    now = float(simulation_time)
    if not math.isfinite(now) or now < 0.0:
        raise ValueError("v39 slot-retention time is invalid.")
    efss_by_id = efss_result.by_vehicle_id()
    retained: list[ResidualVehicleIntent] = []
    retained_count = 0
    for intent in action.intents:
        baseline = efss_by_id.get(intent.vehicle_id)
        previous = previous_passages.get(intent.vehicle_id)
        if baseline is None or previous is None:
            retained.append(intent)
            continue
        entry_time = float(getattr(previous, "entry_time"))
        entry_speed = float(getattr(previous, "target_entry_speed_mps"))
        physical_earliest = (
            baseline.trajectory_earliest_entry_time
            if baseline.trajectory_earliest_entry_time is not None
            else baseline.natural_entry_time
        )
        remains_feasible = bool(
            entry_time + 1.0e-6 >= max(now, physical_earliest)
            and entry_time <= baseline.latest_entry_time + 1.0e-6
            and entry_speed >= 0.0
            and entry_speed <= baseline.baseline_entry_speed_mps + 1.0e-6
        )
        if not remains_feasible:
            retained.append(intent)
            continue
        retained.append(
            replace(
                intent,
                slot_delay_seconds=max(0.0, entry_time - baseline.earliest_entry_time),
                speed_residual_mps=(entry_speed - baseline.baseline_entry_speed_mps),
                target_entry_time=entry_time,
                target_entry_speed_mps=entry_speed,
            )
        )
        retained_count += 1
    return (
        replace(action, intents=tuple(retained)),
        retained_count,
    )
