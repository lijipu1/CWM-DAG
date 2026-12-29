"""Statutory-order prioritized gap control for ICVs at an unsignalized junction.

The historical v39 stack commits open-loop reservations and then repairs them
when SUMO execution, HDV behaviour or the next frame disagree.  Revocation
cascades reorder service and move delay onto vehicles that native SUMO would
have served first (mostly major-road ICVs).  This controller removes the
persistent reservation state entirely:

* Every 0.2 s all plans are recomputed from the measured state (receding
  horizon), so execution drift never has to be "repaired".
* ICVs are planned sequentially in SUMO's statutory right-of-way order
  (prioritized planning).  A higher-priority vehicle is never delayed by a
  lower-priority ICV; the lower-priority ICV only fits into the conflict-point
  time gaps left by vehicles planned before it.
* HDVs are not controllable.  Each HDV occupancy of a conflict point is an
  interval from its earliest physically possible arrival (maximum
  acceleration) to its nominal clearance, and the ICV must keep a PET margin
  from that whole interval.
* SUMO keeps its full junction arbitration unless a robust certificate shows
  that every higher-priority conflicting vehicle is separated by the PET
  margin.  Only then is the approaching-foe right-of-way bit cleared; foes
  already inside the junction are always respected by SUMO (bit 5 stays 0).

The ICV approach profile arrives at the stop line no earlier than the first
feasible slot with the largest reachable entry speed (decelerate early, then
accelerate), which converts stop-and-go gap acceptance into rolling entry.
"""

from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from src.baselines.rule_controller import RuleController
from src.control.control_mode import ControlMode
from src.control.hdv_occupancy_model import FEATURE_NAMES, hdv_context_features
from src.control.hdv_yield_model import (
    APPROACH_LIMIT_M,
    YIELD_FEATURE_NAMES,
    pair_features,
    yield_pair_rows,
)
from src.env.state_reader import VehicleState


APPROACH_PROFILE_VERSION = 'certified_crossing_pair_v7'
_APPROACH_EPS = 1e-8
SPEED_MODE_NATIVE = 0b001_1111
# Permission ladder.  CERTIFIED: the conflict-point certificate replaces SUMO
# right-of-way for approaching and in-junction foes (bit 3 off, bit 5 on).
# COMMITTED_FALLBACK: a committed vehicle whose certificate is lost keeps
# SUMO's in-junction foe check as a last-resort brake (bit 5 off).
SPEED_MODE_CERTIFIED = 0b011_0111
SPEED_MODE_COMMITTED_FALLBACK = 0b001_0111


@dataclass(frozen=True)
class ConflictGapConfig:
    # Stage 7 research envelope. Disabled keys are omitted from historical audits.
    # Stage 8 is opt-in; disabled configuration audits retain historical bytes.
    nrce_two_regime: bool = False
    nrce_max_release_distance_m: float = 22.0
    nrce_loss_trigger_s: float = 1.2
    nrce_promotion_trigger_s: float = 0.8
    nrce_deadline_budget_s: float = 1.5
    nrce_enabled: bool = False
    nrce_budget_s: float | None = None
    nrce_release_uncertified: bool = False
    nrce_defer_overdue: bool = False
    nrce_upstream_cliff_guard: bool = False
    nrce_readmit_free_slot: bool = False
    cliff_include_icv_waiters: bool = False
    reciprocal_upstream_precommit: bool = False
    icv_dynamic_row_enabled: bool = False
    icv_compatible_burst_enabled: bool = False
    icv_upstream_hold_certificate_enabled: bool = False
    reciprocal_active_limit: int = 0
    reciprocal_cluster_limit: int = 0
    icv_dynamic_hysteresis_s: float = 0.45
    icv_dynamic_reorder_advantage_s: float = 0.8
    icv_dynamic_reorder_distance_m: float = 28.0
    reciprocal_passby_enabled: bool = False
    reciprocal_window_s: float = 3.2
    reciprocal_max_rush_s: float = 0.7
    reciprocal_max_yield_s: float = 0.95
    reciprocal_min_net_benefit_s: float = 0.25
    reciprocal_courtesy_fallback: bool = False
    reciprocal_min_entry_speed_mps: float = 4.5
    reciprocal_hdv_intrusion_guard: bool = True
    dynamic_row_operator_path: str | None = None
    wm_counterfactual_scorer_enabled: bool = False
    wm_candidate_margin: float = 0.35
    wm_seconds_weight: float = 0.5
    wm_net_benefit_relax_s: float = 0.25
    reciprocal_explore_prob: float = 0.0
    reciprocal_explore_seed: int = 0
    # Research-only path identity repair; historical control remains the default.
    connection_mapping: str = 'legacy_index_v1'
    control_zone_m: float = 150.0
    prediction_zone_m: float = 260.0
    pet_hdv_s: float = 2.2
    pet_icv_s: float = 2.1
    merge_headway_s: float = 2.0
    merge_entry_gap_m: float = 2.5
    internal_junction_approach_deceleration_mps2: float = 3.0
    merge_entry_margin_s: float = 0.3
    # The merge-entry margin runs from the foe's observed junction entry.  v2
    # used "now" for a foe already inside, which slid the window forward every
    # step and excluded a stopped vehicle's earliest slot (missed thin gaps).
    merge_entry_from_observed_entry: bool = False
    # A planned left-turner still approaching its internal wait position must
    # yield (SUMO rule) to anything on that junction's foe lanes.  A lower
    # priority ICV therefore may not step onto such a lane inside the leader's
    # braking decision interval, or the leader has to brake hard at the wait
    # position even though the crossing itself is separated.
    internal_foe_entry_window: bool = False
    # Only a vehicle starting up near the line needs it: a moving vehicle is
    # already treated as an approaching foe by the left-turner, a standing one
    # is not, so a sudden start is what forces hard braking.
    internal_foe_slow_speed_mps: float = 1000.0
    internal_foe_near_m: float = 1000.0
    # When every vehicle on a certified left-turner's internal foe lanes is
    # itself a certified ICV, their exact plans are already separated, so the
    # certificate replaces SUMO's internal-junction rule as it does at the
    # stop line.  Any HDV or uncertified vehicle there keeps the SUMO rule.
    internal_certified_icv_pass: bool = False  # rejected: real overlaps (see docs)
    # Separation behind an HDV that is already physically committed to the
    # junction (None = the usual PET).  The HDV has decided and only has to be
    # out of the way; passing *ahead* of an HDV keeps the full PET.
    pet_behind_committed_hdv_s: float | None = None
    certificate_extra_margin_s: float = 0.1
    certificate_acceleration_factor: float = 0.8
    hard_pet_floor_s: float = 1.0
    conflict_buffer_m: float = 1.5
    vehicle_length_m: float = 5.0
    icv_plan_acceleration_mps2: float = 2.3
    icv_max_acceleration_mps2: float = 2.6
    plan_deceleration_mps2: float = 2.0
    commit_deceleration_mps2: float = 3.0
    hdv_max_acceleration_mps2: float = 2.4
    hdv_nominal_acceleration_mps2: float = 1.2
    hdv_uncertainty_growth: float = 0.08
    stopped_start_delay_s: float = 1.0
    maximum_speed_mps: float = 13.89
    search_horizon_s: float = 45.0
    search_step_s: float = 0.2
    same_lane_headway_s: float = 1.6
    certificate_activation_distance_m: float = 80.0
    minimum_leader_clear_gap_m: float = 25.0
    # Bounded cooperation: a lower-priority ICV may be planned ahead of a
    # higher-priority ICV only if that ICV's own delay stays within budget.
    courtesy_enabled: bool = False
    courtesy_max_delay_s: float = 1.0
    courtesy_min_benefit_s: float = 4.0
    courtesy_trigger_delay_s: float = 3.0
    courtesy_cumulative_budget_s: float = 1.2
    plan_log: bool = False
    replan_committed_crossing_pair: bool = False
    # Research opt-in: current vehicle footprints bind regardless of ordering.
    # Keep historical control defaults byte-for-byte reproducible in config.
    observed_occupancy_guard: bool = False
    swept_footprint_guard: bool = False
    preconflict_hold_guard: bool = False
    native_hold_handback_guard: bool = False
    # Diagnostic only: log HDV tracks every step and the HDV occupancy
    # intervals used by the planner once per second (no control effect).
    hdv_interval_log: bool = False
    # Diagnostic only: once per second, every (yielding HDV, priority ICV)
    # pair sharing a conflict point, with the ICV's planned arrival, plus ICV
    # tracks, to learn whether an HDV takes the gap in front of an ICV.
    yield_pair_log: bool = False
    # Action-conditioned gap-acceptance head (src/control/hdv_yield_model.py):
    # a yielding HDV predicted to enter before this ICV (given the ICV's
    # current plan) is planned as a precedence vehicle (sticky until one of
    # them has passed), so the ICV's plan is not overturned mid-execution.
    yield_model_path: str | None = None
    yield_intrusion_threshold: float = 0.8
    # Learned HDV occupancy world model (src/control/hdv_occupancy_model.py).
    # The entry bound is the group-conformal lower quantile, never earlier
    # than the physical (maximum-acceleration) earliest arrival; it replaces
    # the analytical start heuristics in both directions.  The clearance
    # uses the conformal upper quantile when set, never earlier than the
    # analytical clearance.
    occupancy_model_path: str | None = None
    occupancy_enter_quantile: float = 0.005
    occupancy_clear_quantile: float | None = None
    # Bounded trust: the model may move the entry bound later than the
    # analytical one by at most this much, so a wrong model can erode the
    # HDV PET margin (2.2 s) by at most this amount, staying above the hard
    # floor.  Moving it earlier (more conservative) is unrestricted.
    occupancy_max_raise_s: float = 1.0
    # Plan with the world model, certify with bounded trust: the speed plan
    # may use a larger raise (None = same as the certificate), but release
    # from SUMO's right-of-way checks still requires the bounded interval.
    occupancy_plan_max_raise_s: float | None = None
    # Planning-only clearance quantile (the certificate keeps its own end):
    # lets the speed plan aim at when the HDV will really have cleared.
    occupancy_plan_clear_quantile: float | None = None
    staging_enabled: bool = False
    staging_distance_m: float = 12.0
    staging_deceleration_mps2: float = 1.8
    # Native-counterfactual arbitration: hand a vehicle back to SUMO when the
    # safe plan is predicted to serve it much later than native SUMO would.
    native_deferral_enabled: bool = False
    # An ICV already standing at its stop line for this long, with no slot in
    # sight, is handed to SUMO (full right-of-way checks, native gap
    # acceptance) instead of being held at speed zero by the plan.
    stopped_release_after_s: float | None = None
    # A not-yet-planned ICV already past its hold point binds even a committed
    # planner: both being unable to stop must not mean ignoring each other.
    entered_icv_binds_committed: bool = False
    # Only a planner that really cannot stop may ignore a committed ICV; the
    # comfortable-stop test alone calls a braking left-turner "committed".
    committed_needs_irreversible: bool = False
    hdv_yield_needs_irreversible: bool = False
    hdv_yield_stop_deceleration_mps2: float = 4.5
    # A slow vehicle that rolled this far past an internal wait position while
    # stopping there has not been released; it still waits for its slot.
    hold_overshoot_tolerance_m: float = 0.0
    stopped_release_min_slot_s: float = 3.0
    stopped_release_distance_m: float = 3.0
    # Deterministic rule file (src/control/policy_rules.py), evaluated online.
    policy_rules_path: str | None = None
    native_proxy_gap_s: float = 1.0
    native_deferral_threshold_s: float = 3.0
    # Estimated extra time until native service, used only for elective hand-back.
    native_service_delay_s: float = 0.0
    native_deferral_minimum_distance_m: float = 15.0
    # Far from the line the native proxy is noisy and the plan can still
    # improve; a deferral is sticky, so it should not be decided out there.
    native_deferral_maximum_distance_m: float = math.inf
    # Commitment latch: never hand a certified ICV back to SUMO, nor a moving
    # ICV within this distance of its line.  Traced events (seeds 5304, 6102)
    # show SUMO accelerating such a vehicle and then braking at 9 m/s^2.
    handback_latch_distance_m: float | None = None
    # Certificate-dependency lock: do not hand back an ICV that a certified
    # ICV was planned to pass in front of although SUMO gives it priority;
    # back in SUMO it reclaims that priority and voids the certificate.
    handback_dependency_lock: bool = False
    # Exempt standing vehicles from the lock (the traced events were moving
    # hand-backs; a stopped left-turner held at its internal wait position by
    # the lock instead of being released overlapped at seed 1047).
    handback_dependency_lock_stopped_exempt: bool = False
    # Keep the native proxy of the adopted plan only (trial passes for
    # courtesy/arbitration no longer overwrite it).
    native_proxy_adopted_only: bool = False
    # A committed ICV that lost its certificate keeps it only if it can no
    # longer stop before its next conflict point (4.5 m/s^2, 0.2 s reaction).
    # Without this a vehicle creeping a few centimetres past an internal wait
    # position counted as committed and kept a stale certificate (overlaps on
    # seeds 1042 and 1047 at p100).
    certificate_keep_needs_unstoppable: bool = False
    # Certified left-turners within 2 m of their internal wait position drive
    # under SUMO's full right-of-way rules (speedMode 31) instead of 23.
    internal_wait_native_rules: bool = False  # rejected: deadlock at seed 1042
    # No courtesy promotion or pair negotiation involving a two-stage left
    # turn (internal wait position), as the promoted or the yielding vehicle:
    # SUMO counts leaving the wait position as entering the conflict, so a
    # geometrically separated plan is an SSM collision (seeds 1042, 1047).
    promotion_excludes_internal_wait: bool = False
    # Gap-cliff awareness: a waiting vehicle (HDV or handed-back ICV at its
    # line) whose earliest departure jumps by more than this many seconds
    # because of planned ICV timing vetoes an order change (regret check).
    cliff_veto_s: float | None = None
    # Hand a delayed ICV back to native timing when its plan alone pushes a
    # waiting vehicle over a gap cliff (subject to the latch and lock above).
    cliff_relief: bool = False
    # HDVs following a planned ICV inherit its delay in the cliff estimate.
    cliff_follow_distance_m: float = 40.0
    # Reversible hand-back: a handed-back ICV is re-planned in the background
    # and taken back when the plan serves it clearly earlier than native.
    reversible_handback: bool = False
    readmit_min_gain_s: float = 1.0
    readmit_min_distance_m: float = 6.0
    readmit_hysteresis_s: float = 3.0
    readmit_check_interval_s: float = 0.6
    # ICV-ICV pair negotiation (phase 2): a delayed ICV may go ahead of an
    # uncommitted ICV it conflicts with when a weighted squared-delay cost
    # (operator slot compute_dynamic_row_priority) falls, the other ICV loses
    # at most negotiation_max_second_delay_s, every other vehicle stays within
    # the regret budget and no gap cliff is created.  HDV order never changes,
    # and certificates are computed exactly as before.
    pair_negotiation: bool = False
    negotiation_window_s: float = 3.5
    negotiation_min_delay_s: float = 1.0
    negotiation_min_gain_s: float = 0.5
    negotiation_max_second_delay_s: float = 1.2
    negotiation_max_pairs: int = 3
    # Operator file (src/control/policy_operators.py); None = hand-written defaults.
    policy_operators_path: str | None = None
    # Native counterfactual deadline (step C).  The NCF model predicts, from
    # boundary records only (first time each vehicle is within 150 m; identical
    # in native and controlled runs), a conformal lower bound on when a vehicle
    # would enter under SUMO-native driving.  deadline = t_b + bound + delta.
    # An ICV planned to enter after its deadline and blocked by uncommitted ICVs
    # is tried for promotion; it is accepted only if it gains ncf_min_benefit_s,
    # every other vehicle stays within the regret budget, no gap cliff is
    # created (when enabled) and no other vehicle is pushed past its own
    # deadline.  Certificates are unchanged.  No native result is read.
    ncf_model_path: str | None = None
    ncf_quantile: float = 0.05
    ncf_delta_s: float = 1.5
    ncf_update_interval_s: float = 1.0
    ncf_promotion: bool = False
    ncf_min_benefit_s: float = 1.0
    ncf_boundary_m: float = 150.0
    # Regret budget measured against the NCF deadline: a vehicle may lose more
    # than the regret budget versus the statutory shadow plan while it stays
    # within its own deadline (the per-vehicle native reference), instead of
    # the fixed budget alone.  Applies to every regret check while enabled.
    ncf_deadline_budget: bool = False
    ncf_max_trials: int = 1  # overdue candidates tried per step (most overdue first)
    # Teacher-guided world-model RL (src/wmrl).  Every rl_interval_s the
    # residual actor maps vehicle tokens to per-ICV (p, delta): p reorders
    # ICVs among themselves in the planning order (statutory rank - scale * p;
    # HDV handling unchanged), delta is a yield delay added to the entry lower
    # bound of an uncommitted ICV.  The planner, certificates and speedMode
    # ladder are unchanged, so a zero residual is the teacher configuration.
    rl_enabled: bool = False
    rl_policy_path: str | None = None
    rl_interval_s: float = 1.0
    rl_priority_scale: float = 3.0
    rl_priority_order: str = 'legacy_v2'
    rl_delay_max_s: float = 3.0
    # Legacy preserves historical action semantics. The research v3 contract
    # bounds voluntary yielding relative to the first controllable arrival,
    # so a held positive residual cannot move its deadline forward forever.
    rl_delay_reference: str = 'receding_v2'
    rl_bilateral_enabled: bool = False
    rl_rush_max_s: float = 0.8
    rl_rush_acceleration_max_mps2: float = 2.6
    rl_explore_std: float = 0.0
    rl_explore_resample: float = 0.5  # probability of redrawing a vehicle's noise each interval
    rl_explore_fraction: float = 1.0  # probability that a redrawn noise is non-zero (sparse exploration)
    # Intervention gate (third action g in [-1, 1]): g > 0.5 requests a hand-back
    # of the ICV to SUMO (same safety conditions as every other hand-back);
    # g < -0.5 vetoes the teacher's native-proxy / rule hand-back this interval.
    rl_gate_enabled: bool = True
    rl_explore_gate: float = 0.0  # probability of a random gate flip (+ or -) when noise is redrawn
    rl_seed: int = 0
    rl_transition_log: bool = False
    # Yield-chain reachability for HDVs waiting at their hold point.
    yield_chain_enabled: bool = True
    yield_chain_maximum_speed_mps: float = 2.0
    yield_chain_hold_distance_m: float = 3.0  # also applies inside the junction
    yield_chain_reaction_s: float = 1.0
    yield_chain_minimum_gap_s: float = 1.0

    def __post_init__(self):
        if not all(np.isfinite(v) and v >= 0 for v in (self.wm_candidate_margin, self.wm_seconds_weight, self.wm_net_benefit_relax_s)):
            raise ValueError('Invalid world-model fusion bound')
        if not np.isfinite(self.reciprocal_explore_prob) or not 0 <= self.reciprocal_explore_prob <= 1:
            raise ValueError("Exploration probability must be in [0,1]")
        if type(self.reciprocal_explore_seed) is not int:
            raise ValueError("Exploration seed must be an integer")
        if self.reciprocal_passby_enabled:
            if not all((self.observed_occupancy_guard, self.swept_footprint_guard, self.preconflict_hold_guard)):
                raise ValueError('Reciprocal pass-by requires all occupancy guards')
            if not self.reciprocal_hdv_intrusion_guard:
                raise ValueError('Reciprocal pass-by requires HDV intrusion protection')
            for value in (self.reciprocal_window_s, self.reciprocal_max_rush_s,
                          self.reciprocal_max_yield_s, self.reciprocal_min_entry_speed_mps,
                          self.reciprocal_min_net_benefit_s):
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError('Invalid reciprocal timing/speed bound')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "ConflictGapConfig":
        values = dict(raw or {})
        known = {name for name in cls.__dataclass_fields__}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown conflict-gap options: {unknown}")
        repair = values.get("replan_committed_crossing_pair", False)
        if not isinstance(repair, bool) or (repair and not all(values.get(guard, False) for guard in (
                "observed_occupancy_guard", "swept_footprint_guard", "preconflict_hold_guard"))):
            raise ValueError("Committed pair replanning requires the observed, swept-footprint and preconflict guards")
        native_delay = values.get('native_service_delay_s', cls.native_service_delay_s)
        if not isinstance(native_delay, (int, float)) or not 0 <= native_delay < math.inf:
            raise ValueError('Native service delay must be finite and nonnegative')
        if values.get('rl_delay_reference','receding_v2') not in ('receding_v2','admission_v3'):
            raise ValueError('Unknown RL delay reference')
        if values.get('rl_priority_order', 'legacy_v2') not in ('legacy_v2', 'arrival_bounded_v1', 'neutral_regret_v2'):
            raise ValueError('Unknown RL priority order')
        if values.get('rl_priority_order') in ('arrival_bounded_v1', 'neutral_regret_v2') and not (
                values.get('rl_bilateral_enabled') and 0 < values.get('rl_rush_max_s', cls.rl_rush_max_s) < float('inf')):
            raise ValueError('Arrival-bounded priority requires bilateral actions and a positive finite rush window')
        if values.get('rl_priority_order') == 'neutral_regret_v2' and not (
                0 <= values.get('courtesy_max_delay_s', cls.courtesy_max_delay_s) < float('inf')):
            raise ValueError('The neutral-priority comparison requires a finite nonnegative delay budget')
        if values.get('connection_mapping', 'legacy_index_v1') not in ('legacy_index_v1', 'topology_v1'):
            raise ValueError('Unknown junction connection mapping')
        if values.get("preconflict_hold_guard", False) and not (
            values.get("swept_footprint_guard") and values.get("observed_occupancy_guard")
        ):
            raise ValueError("A preconflict hold requires observed occupancy and swept footprints")
        if values.get("native_hold_handback_guard", False) and not values.get("preconflict_hold_guard", False):
            raise ValueError("Native hold hand-back protection requires preconflict waiting geometry")
        if values.get('nrce_enabled') and (
            values.get('nrce_budget_s') is None or not 0 < values['nrce_budget_s'] <= 2.
        ):
            raise ValueError('NRCE requires an explicit positive budget at most two seconds')
        if values.get('nrce_two_regime'):
            if not values.get('nrce_enabled'):
                raise ValueError('Two-regime control requires NRCE')
            for key in ('nrce_max_release_distance_m', 'nrce_loss_trigger_s',
                        'nrce_promotion_trigger_s', 'nrce_deadline_budget_s'):
                if key in values and (not math.isfinite(values[key]) or values[key] <= 0):
                    raise ValueError('Invalid two-regime bound: ' + key)
        return cls(**values)


@dataclass(frozen=True)
class _Connection:
    movement: str
    from_lane: str
    internal: tuple[str, ...]
    offsets: tuple[float, ...]
    path_length: float
    speed_limit: float
    link_index: int
    outgoing_edge: str
    hold_point: float  # stop line (0) or internal junction wait position


@dataclass
class _Vehicle:
    vehicle_id: str
    vehicle_type: str
    connection: _Connection
    s: float
    speed: float
    acceleration: float
    inside: bool
    distance: float
    lane_id: str
    speed_factor: float = 1.0
    approach_hold: float | None = None

    @property
    def planning_hold(self) -> float:
        if self.vehicle_type == "ICV" and self.approach_hold is not None:
            return self.approach_hold
        return self.connection.hold_point


def _approach_holds(connections, pairs, clearance):
    """Earliest coordinate at which each managed ICV can wait outside every swept crossing."""
    holds = {}
    for pair in pairs:
        bounds = pair["front_bounds"]
        for lane, entry in ((pair["lane_a"], bounds[0]), (pair["lane_b"], bounds[2])):
            native = connections[lane].hold_point
            if native > 0 and entry <= native + clearance:
                holds[lane] = min(holds.get(lane, native), entry - clearance)
    return holds


def _native_hold_crossings(connections, pairs):
    """Peer front coordinates at which their swept body clears the SUMO wait position's conflict."""
    crossings = {}
    for pair in pairs:
        a, b = pair["lane_a"], pair["lane_b"]
        lo_a, hi_a, lo_b, hi_b = pair["front_bounds"]
        for lane, peer, lo, hi, peer_end in ((a, b, lo_a, hi_a, hi_b), (b, a, lo_b, hi_b, hi_a)):
            hold = connections[lane].hold_point
            if hold > 0 and lo <= hold <= hi:
                ends = crossings.setdefault(lane, {})
                ends[peer] = max(ends.get(peer, peer_end), peer_end)
    return crossings


def _occupies_conflict(vehicle: _Vehicle, point: float, extent: float, length: float) -> bool:
    """Current front/rear footprint intersects this conflict area, not a future ETA."""
    return bool(vehicle.inside and vehicle.s >= point - extent
                and vehicle.s - length <= point + extent)


@dataclass
class _Plan:
    """Longitudinal plan: reach the hold point at ``entry_time``."""

    entry_time: float
    entry_speed: float
    hold_point: float
    acceleration: float
    speed_limit: float
    free_flow_entry_time: float
    next_speed: float
    feasible: bool
    binding_vehicle_ids: tuple[str, ...] = ()

    def time_at(self, s: float, now: float, vehicle: _Vehicle) -> float:
        if vehicle.s >= self.hold_point - 1.0e-6:
            return now + _travel_time(
                s - vehicle.s, vehicle.speed, self.acceleration, self.speed_limit
            )
        if s <= self.hold_point:
            return self.entry_time
        return self.entry_time + _travel_time(
            s - self.hold_point, self.entry_speed, self.acceleration, self.speed_limit
        )


def _travel_time(distance: float, v0: float, a: float, vmax: float) -> float:
    if distance <= 0.0:
        return 0.0
    v0 = max(0.0, min(v0, vmax))
    t_acc = (vmax - v0) / a
    d_acc = (v0 + vmax) * 0.5 * t_acc
    if distance <= d_acc:
        return (-v0 + math.sqrt(v0 * v0 + 2.0 * a * distance)) / a
    return t_acc + (distance - d_acc) / vmax


def _travel_time_array(distance: float, v0: np.ndarray, a: float, vmax: float) -> np.ndarray:
    if distance <= 0.0:
        return np.zeros_like(v0)
    v0 = np.clip(v0, 0.0, vmax)
    t_acc = (vmax - v0) / a
    d_acc = (v0 + vmax) * 0.5 * t_acc
    short = (-v0 + np.sqrt(v0 * v0 + 2.0 * a * distance)) / a
    long = t_acc + (distance - d_acc) / vmax
    return np.where(distance <= d_acc, short, long)


def _turn_speed_cap(
    distance: float, entry_limit: float, maximum_speed: float,
    deceleration: float, interval: float,
) -> float | None:
    """Largest next speed that leaves enough distance to meet the turn limit."""
    if distance <= 0.0 or entry_limit >= maximum_speed:
        return None
    # SUMO advances by the new speed times the simulation step. After this
    # step the remaining distance must cover braking from that speed to the
    # entry limit. If this step crosses the line, the entry limit applies now.
    speed_change = deceleration * interval
    bound = math.sqrt(entry_limit**2 + speed_change**2 + 2 * deceleration * distance) - speed_change
    if bound >= maximum_speed:
        return None
    return max(entry_limit, bound)


def _approach_free_time(distance, v0, a, b, vmax, entry_cap):
    """Earliest free approach arriving within the curve speed limit."""
    free = _travel_time(distance, v0, a, vmax)
    start = max(0., min(v0, vmax))
    if distance <= .05 or min(vmax, start + a * free) <= entry_cap:
        return free
    braking_distance = (start**2 - entry_cap**2) / (2 * b)
    if distance < braking_distance:
        # At the braking boundary roundoff can put the observed position just
        # below the stopping-distance formula. Keep the earliest possible time
        # to meet the speed cap on the grid. The full distance and endpoint
        # checks still reject every slot when the braking room is insufficient.
        if braking_distance - distance <= _APPROACH_EPS:
            return (start - entry_cap) / b
        return free
    peak = min(vmax, math.sqrt((2 * a * b * distance + b * start**2 + a * entry_cap**2) / (a + b)))
    up = max(0., (peak - start) / a)
    down = max(0., (peak - entry_cap) / b)
    cruise = max(0., distance - (start + peak) * up / 2 - (entry_cap + peak) * down / 2)
    return up + down + cruise / vmax


def _approach_profiles(
    *,
    v0: float,
    distance: float,
    tau: np.ndarray,
    a: float,
    b: float,
    vmax: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Entry speed and next-step speed for arriving after ``tau`` seconds.

    For each horizon the vehicle maximises its entry speed: if it has time to
    spare it decelerates first (rate ``b``) and accelerates last (rate ``a``);
    if even an immediate stop overshoots the requested time it stops at the
    hold point (entry speed 0).
    """

    v0 = max(0.0, min(v0, vmax))
    tau = np.maximum(tau, 1.0e-3)
    entry = np.zeros_like(tau)
    nxt = np.zeros_like(tau)
    if distance <= 0.05:
        # At the hold point: start now or hold. "Now" is relative to the
        # minimum time needed to cover the residual distance, otherwise a
        # vehicle a few centimetres short of the line is held forever.
        go = tau <= _travel_time(distance, v0, a, vmax) + dt + 1.0e-6
        entry[:] = 0.0
        nxt[:] = np.where(go, min(vmax, v0 + a * dt), 0.0)
        return entry, nxt
    cruise = distance >= v0 * tau
    sample_time = np.minimum(dt, tau)
    # Coast first, accelerate last. Once the speed cap is reached, the
    # additional distance above coasting grows linearly instead of quadratically.
    surplus = np.maximum(0.0, distance - v0 * tau)
    headroom = vmax - v0
    time_to_cap = headroom / a
    acceleration_time = np.sqrt(2.0 * surplus / a)
    if headroom > 0.0:
        acceleration_time = np.where(
            surplus > 0.5 * headroom * time_to_cap,
            surplus / headroom + 0.5 * time_to_cap,
            acceleration_time,
        )
    acceleration_time = np.minimum(acceleration_time, tau)
    cruise_entry = np.minimum(vmax, v0 + a * acceleration_time)
    cruise_next = np.minimum(vmax, v0 + a * np.maximum(0.0, sample_time - (tau - acceleration_time)))
    # Brake first, then accelerate from the valley speed. The uncapped
    # solution applies when the final speed never exceeds vmax.
    c = b * tau - v0
    k = (b * v0 * v0 + a * c * c - 2.0 * b * b * distance) / (a + b)
    disc = c * c - k
    root = -c + np.sqrt(np.maximum(disc, 0.0))
    eps = 1.0e-9
    brake_time = (v0 - root) / b
    uncapped = ((disc >= -eps) & (root >= -eps) & (root <= v0 + eps) &
                (brake_time <= tau + eps) & (root + a * (tau - brake_time) <= vmax + eps))
    # For a final cruise at vmax, integrate the deficit below vmax during
    # braking and acceleration. Solving those two trapezoids gives the valley.
    deficit = np.maximum(0.0, vmax * tau - distance)
    cap_drop = np.sqrt((2.0 * deficit + headroom * headroom / b) / (1.0 / a + 1.0 / b))
    capped_valley = vmax - cap_drop
    capped_brake_time = (v0 - capped_valley) / b
    capped = ((capped_valley >= -eps) & (capped_brake_time >= -eps) &
              (capped_brake_time + cap_drop / a <= tau + eps))
    valid = uncapped | capped
    valley = np.clip(np.where(capped, capped_valley, root), 0.0, v0)
    brake_time = (v0 - valley) / b
    decel_entry = np.minimum(vmax, valley + a * np.maximum(0.0, tau - brake_time))
    decel_next = np.minimum(vmax, v0 - b * np.minimum(sample_time, brake_time)
                            + a * np.maximum(0.0, sample_time - brake_time))
    # Stop at the hold point when no rolling profile fits.
    stop_rate = max(b, v0 * v0 / max(2.0 * distance, 0.1))
    stop_next = max(0.0, v0 - stop_rate * dt)
    entry = np.where(cruise, cruise_entry, np.where(valid, decel_entry, 0.0))
    nxt = np.where(cruise, cruise_next, np.where(valid, decel_next, stop_next))
    return entry, np.maximum(nxt, 0.0)


def _limit_approach_endpoint(entry, next_speed, *, entry_cap, v0, distance, tau, a, b, vmax, dt):
    """Keep a capped arrival speed consistent with the distance, arrival time and first command."""
    valid = np.ones_like(entry, dtype=bool)
    end = np.minimum(entry, entry_cap)
    clipped = entry > entry_cap
    if distance <= 0.05:
        return end, next_speed, valid

    # Clipping the endpoint after computing the approach can require an instantaneous speed drop.
    # For fixed start/end speeds the upper envelope accelerates then brakes. The lower envelope
    # brakes then accelerates. Their integrals bound every distance possible at this arrival time.
    t = tau
    terminal = end
    start = max(0., min(v0, vmax))
    peak_time = np.clip((terminal + b * t - start) / (a + b), 0., t)
    peak = start + a * peak_time
    maximum_distance = (start + peak) * peak_time / 2 + (peak + terminal) * (t - peak_time) / 2
    maximum_distance -= np.maximum(peak - vmax, 0.)**2 * (.5 / a + .5 / b)
    valley_time = np.clip((start - terminal + a * t) / (a + b), 0., t)
    valley = start - b * valley_time
    minimum_distance = (start + valley) * valley_time / 2 + (valley + terminal) * (t - valley_time) / 2
    minimum_distance += np.minimum(valley, 0.)**2 * (.5 / a + .5 / b)
    eps = _APPROACH_EPS
    valid = ((v0 <= vmax + eps) & (terminal <= start + a * t + eps)
             & (start <= terminal + b * t + eps) & (distance >= minimum_distance - eps)
             & (distance <= maximum_distance + eps))
    if not clipped.any():
        return end, next_speed, valid

    # Both envelopes have the same endpoints and obey the same limits. Their convex
    # interpolation gives an approach covering exactly the requested distance.
    weight = np.clip((distance - minimum_distance) / np.maximum(maximum_distance - minimum_distance, eps), 0., 1.)
    sample = np.minimum(dt, t)
    upper = np.minimum(np.minimum(vmax, start + a * sample), terminal + b * (t - sample))
    lower = np.maximum(np.maximum(0., start - b * sample), terminal - a * (t - sample))
    command = next_speed.copy()
    command[clipped] = (lower + weight * (upper - lower))[clipped]
    return end, command, valid


class _JunctionGeometry:
    def __init__(
        self,
        *,
        project_root: Path,
        movement_map: Mapping[str, Any],
        libsumo: Any,
        junction_id: str,
        swept_footprint_guard: bool = False,
        vehicle_length_m: float = 5.0,
        preconflict_clearance: float | None = None,
    ):
        self.junction_id = str(junction_id)
        zones = json.loads(
            (
                project_root / "data" / "metadata" / f"junction_{junction_id}_conflict_zones.json"
            ).read_text(encoding="utf-8")
        )
        net_file = Path(str(movement_map["source"]))
        self.response = _junction_response(net_file, self.junction_id)
        self.internal_foes = _internal_junction_foes(net_file, self.junction_id)
        self.connections: dict[str, _Connection] = {}
        self.by_internal: dict[str, _Connection] = {}
        self.by_movement: dict[str, list[_Connection]] = {}
        self._topology = None
        self._topology_inputs = (net_file, movement_map)
        for movement in movement_map["movements"]:
            for lane in movement["connection_lanes"]:
                internal = tuple(str(x) for x in lane["internal_lanes"])
                lengths = [float(libsumo.lane.getLength(x)) for x in internal]
                offsets = tuple(float(sum(lengths[:i])) for i in range(len(lengths)))
                speed_limit = min(float(libsumo.lane.getMaxSpeed(x)) for x in internal)
                cont = len(internal) > 1
                conn = _Connection(
                    movement=str(movement["movement"]),
                    from_lane=str(lane["from_lane"]),
                    internal=internal,
                    offsets=offsets,
                    path_length=float(sum(lengths)),
                    speed_limit=speed_limit,
                    link_index=int(lane["link_index"]),
                    outgoing_edge=str(movement["outgoing_edge"]),
                    hold_point=float(lengths[0]) if cont else 0.0,
                )
                self.connections[conn.from_lane] = conn
                for name in internal:
                    self.by_internal[name] = conn
                self.by_movement.setdefault(conn.movement, []).append(conn)
        # Conflict points between connections keyed by (from_lane_i, from_lane_j).
        # (s_self, s_other, merge, half-extent along self, half-extent along other)
        self.conflicts: dict[
            tuple[str, str], list[tuple[float, float, bool, float, float]]
        ] = {}
        for zone in zones["zones"]:
            evidence = zone["geometry_evidence"]
            for point in evidence["crossing_points"]:
                ca = self.by_internal.get(str(point["lane_a"]))
                cb = self.by_internal.get(str(point["lane_b"]))
                if ca is None or cb is None:
                    continue
                sa = float(point["distance_from_stop_line_a_m"])
                sb = float(point["distance_from_stop_line_b_m"])
                merge = (
                    abs(sa - ca.path_length) < 1.0 and abs(sb - cb.path_length) < 1.0
                )
                ext_a, ext_b = _conflict_extents(
                    libsumo, str(point["lane_a"]), str(point["lane_b"]),
                    float(point["x"]), float(point["y"]), merge,
                )
                self.conflicts.setdefault((ca.from_lane, cb.from_lane), []).append(
                    (sa, sb, merge, ext_a, ext_b)
                )
                self.conflicts.setdefault((cb.from_lane, ca.from_lane), []).append(
                    (sb, sa, merge, ext_b, ext_a)
                )
        self.approach_holds = {}
        self.native_hold_crossings = {}
        self.swept_footprint_evidence = None
        if swept_footprint_guard:
            from src.control.swept_footprint import expand_conflicts
            # This research contract covers both observed types but controls
            # only ICV. Reject incompatible bodies instead of silently clipping.
            for kind in ('ICV', 'HDV'):
                if (abs(libsumo.vehicletype.getLength(kind) - vehicle_length_m) > 1e-8
                        or libsumo.vehicletype.getWidth(kind) > 1.8 + 1e-8):
                    raise ValueError('Vehicle dimensions exceed swept-footprint contract')
            self.swept_footprint_evidence = expand_conflicts(
                libsumo, movement_map, self.conflicts, vehicle_length_m, 1.8)
            from src.control.live_swept_guard import LiveSweptCorridor
            self.live_swept_corridor = LiveSweptCorridor(libsumo, movement_map, vehicle_length_m, 1.8)
            if preconflict_clearance is not None:
                self.approach_holds = _approach_holds(
                    self.connections, self.swept_footprint_evidence["pairs"], preconflict_clearance
                )
                self.swept_footprint_evidence["managed_approach_holds"] = self.approach_holds
                self.native_hold_crossings = _native_hold_crossings(
                    self.connections, self.swept_footprint_evidence["pairs"])

    def yields(self, low: _Connection, high: _Connection) -> bool:
        """True if SUMO requires ``low`` to yield to ``high``."""

        bits = self.response.get(low.link_index, "")
        index = len(bits) - 1 - high.link_index
        return 0 <= index < len(bits) and bits[index] == "1"

    def connection_for(self, state: VehicleState) -> _Connection | None:
        lane = str(state.lane_id)
        if lane in self.connections:
            return self.connections[lane]
        if lane in self.by_internal:
            return self.by_internal[lane]
        candidates = self.by_movement.get(str(state.movement_id), [])
        if not candidates:
            return None
        index = _lane_index(lane)
        return min(candidates, key=lambda c: abs(_lane_index(c.from_lane) - index))

    def topology_connection_for(self, state: VehicleState) -> _Connection | None:
        """Resolve edge-local index aliases while retaining uncertain choices."""
        old = self.connection_for(state)
        if old is None or str(state.lane_id) in self.by_internal:
            return old
        if self._topology is None:
            from src.control.lane_topology import LaneTopology
            self._topology = LaneTopology(*self._topology_inputs)
        lane, _ = self._topology.resolve(state.movement_id, state.lane_id, old.from_lane)
        return self.connections[lane]


def _lane_direction(libsumo: Any, lane: str, x: float, y: float) -> np.ndarray:
    shape = np.asarray(libsumo.lane.getShape(lane), dtype=float)
    best = (math.inf, np.array([1.0, 0.0]))
    for p, q in zip(shape[:-1], shape[1:]):
        d = q - p
        norm = float(np.dot(d, d))
        if norm <= 0.0:
            continue
        t = float(np.clip(np.dot(np.array([x, y]) - p, d) / norm, 0.0, 1.0))
        dist = float(np.linalg.norm(p + t * d - np.array([x, y])))
        if dist < best[0]:
            best = (dist, d / math.sqrt(norm))
    return best[1]


def _conflict_extents(
    libsumo: Any, lane_a: str, lane_b: str, x: float, y: float, merge: bool,
    vehicle_width: float = 1.8, minimum: float = 1.5, maximum: float = 8.0,
) -> tuple[float, float]:
    """Half-length of the lane-area overlap along each path at a crossing.

    A centreline crossing at angle theta is a conflict *area*: along path A
    it spans  w_B / (2 sin theta) + w_vehicle / (2 tan theta).  Shallow
    crossings (about 30 degrees here) are several metres long.
    """

    if merge:
        return minimum, minimum
    da = _lane_direction(libsumo, lane_a, x, y)
    db = _lane_direction(libsumo, lane_b, x, y)
    sin_t = abs(float(da[0] * db[1] - da[1] * db[0]))
    cos_t = abs(float(np.dot(da, db)))
    sin_t = max(sin_t, 0.15)
    wa = float(libsumo.lane.getWidth(lane_a))
    wb = float(libsumo.lane.getWidth(lane_b))
    ext_a = wb / (2.0 * sin_t) + vehicle_width * cos_t / (2.0 * sin_t)
    ext_b = wa / (2.0 * sin_t) + vehicle_width * cos_t / (2.0 * sin_t)
    clip = lambda v: float(min(maximum, max(minimum, v)))  # noqa: E731
    return clip(ext_a), clip(ext_b)


def _internal_junction_foes(net_file: Path, junction_id: str) -> dict[str, frozenset[str]]:
    """Foe lanes of each internal junction (left-turn waiting position)."""

    prefix = f":{junction_id}_"
    result: dict[str, frozenset[str]] = {}
    for _event, element in ET.iterparse(str(net_file), events=("end",)):
        if (
            element.tag == "junction"
            and element.get("type") == "internal"
            and str(element.get("id", "")).startswith(prefix)
        ):
            result[str(element.get("id"))] = frozenset(
                str(element.get("intLanes", "")).split()
            )
        if element.tag in {"edge", "connection"}:
            element.clear()
    return result


def _junction_response(net_file: Path, junction_id: str) -> dict[int, str]:
    for _event, element in ET.iterparse(str(net_file), events=("end",)):
        if element.tag == "junction" and element.get("id") == junction_id:
            return {
                int(request.get("index")): str(request.get("response"))
                for request in element.findall("request")
            }
        if element.tag in {"edge", "connection"}:
            element.clear()
    raise ValueError(f"Junction {junction_id} has no request table")


def _physically_committed(
    vehicle: _Vehicle, cfg: ConflictGapConfig, *, reaction_s: float = 0.2
) -> bool:
    """True once the vehicle can no longer stop before its hold point.

    A vehicle standing at the stop line is *not* committed: treating it as
    committed made a priority ICV wait for a yielding SUMO HDV (deadlock).
    """

    hold = vehicle.planning_hold
    if vehicle.s > hold + 0.05:
        return True
    if vehicle.speed < 0.5:
        return False
    stop = vehicle.speed * vehicle.speed / (2.0 * cfg.commit_deceleration_mps2)
    return hold - vehicle.s < stop + vehicle.speed * reaction_s + 0.5


def _irreversibly_entered(vehicle: _Vehicle, *, hard_deceleration_mps2: float = 4.5) -> bool:
    """The driver has really gone, not merely failed a comfortable-stop test.

    ``_physically_committed`` uses a comfortable deceleration, but SUMO drivers
    yielding late brake harder than that and stop at the hold point.  Here the
    vehicle must be moving, not braking, and past its hold point or unable to
    stop before it even at full braking.
    """

    if vehicle.speed < 1.0 or vehicle.acceleration < -1.0:
        return False
    gap = vehicle.planning_hold - vehicle.s
    return gap < 0.5 or gap < vehicle.speed * vehicle.speed / (2.0 * hard_deceleration_mps2)


def _lane_index(lane_id: str) -> int:
    try:
        return int(str(lane_id).rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


@dataclass
class _Audit:
    planned_icv_steps: int = 0
    certified_steps: int = 0
    certified_entries: int = 0
    native_entries: int = 0
    delayed_plan_steps: int = 0
    stop_plan_steps: int = 0
    infeasible_plan_steps: int = 0
    committed_without_certificate_steps: int = 0
    courtesy_insertions: int = 0
    promotion_trials: int = 0
    native_deferrals: int = 0
    stopped_releases: int = 0
    standstill_releases: int = 0
    promotions_dropped: int = 0
    arbiter_promotions: int = 0
    maximum_order_regret_s: float = 0.0
    rl_priority_reorders_tested: int = 0
    rl_priority_reorders_rejected: int = 0
    committed_pair_replans_tested: int = 0
    committed_pair_replans_accepted: int = 0
    learned_intervals: int = 0
    learned_out_of_support: int = 0
    predicted_intrusions: int = 0
    policy_deferrals: int = 0
    learned_start_shift_s: float = 0.0
    learned_end_shift_s: float = 0.0
    handback_latched: int = 0
    handback_dependency_blocked: int = 0
    native_hold_handback_blocked: int = 0
    cliff_vetoes: int = 0
    cliff_reliefs: int = 0
    readmission_trials: int = 0
    readmissions: int = 0
    negotiation_trials: int = 0
    negotiation_swaps: int = 0
    operator_deferrals: int = 0
    operator_readmit_vetoes: int = 0
    stale_certificates_dropped: int = 0
    ncf_records: int = 0
    ncf_at_risk_steps: int = 0
    ncf_trials: int = 0
    ncf_promotions: int = 0
    ncf_pareto_vetoes: int = 0
    ncf_no_benefit: int = 0
    ncf_regret_rejects: int = 0
    ncf_benefit_sum_s: float = 0.0
    rl_deferrals: int = 0
    rl_vetoes: int = 0
    certified_vehicle_ids: set[str] = field(default_factory=set)
    entered_vehicle_ids: set[str] = field(default_factory=set)

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["certified_vehicle_ids"] = len(self.certified_vehicle_ids)
        payload["entered_vehicle_ids"] = len(self.entered_vehicle_ids)
        return payload


class ConflictGapController(RuleController):
    """Receding-horizon prioritized gap control (see module docstring)."""

    def __init__(
        self,
        *,
        project_root: Path,
        gap_config: ConflictGapConfig | None = None,
        audit_dir: Path | None = None,
        supervisor_hook: Any | None = None,
        arbiter_hook: Any | None = None,
        edge_hook: Any | None = None,
        **kwargs: Any,
    ):
        self.project_root = Path(project_root)
        self.gap_config = gap_config or ConflictGapConfig()
        if self.gap_config.connection_mapping not in ('legacy_index_v1', 'topology_v1'):
            raise ValueError('Unknown junction connection mapping')
        self.audit_dir = Path(audit_dir) if audit_dir is not None else None
        self.supervisor_hook = supervisor_hook
        self.arbiter_hook = arbiter_hook
        self.edge_hook = edge_hook
        super().__init__(**kwargs)

    def reset(self) -> None:
        super().reset()
        self.geometry: _JunctionGeometry | None = None
        self.plans: dict[str, _Plan] = {}
        self.certified: set[str] = set()
        self.committed_certified: set[str] = set()
        self.speed_modes: dict[str, int] = {}
        self.commanded: set[str] = set()
        self._native_hdv_guarded: set[str] = set()
        self.gap_audit = _Audit()
        self.managed_ids: set[str] = set()
        self._dynamic_pair_lock: dict[tuple[str, str], tuple[str, str]] = {}
        self.plan_log_rows: list[dict[str, Any]] = []
        self.speed_release_rows: list[dict[str, Any]] = []
        # promoted vehicle -> ICVs it was certified to precede
        self.promotions: dict[str, frozenset[str]] = {}
        # arbitrated promotion -> regret budget it was validated with
        self.promotion_budgets: dict[str, float] = {}
        self.standstill_release: set[str] = set()
        self.speed_factors: dict[str, float] = {}
        self.hard_floor_ok: dict[str, bool] = {}
        self.gap_vehicles: dict[str, _Vehicle] = {}
        self.native_proxy_entry: dict[str, float] = {}
        if self.gap_config.nrce_enabled:
            self.online_time_loss_s: dict[str, float] = {}
            self.initial_proxy_gap_s: dict[str, float] = {}
            self.admission_proxy_entry: dict[str, float] = {}
            self.admission_ncf_deadline: dict[str, float] = {}
            self._nrce_observation: dict[str, tuple[float, float, float]] = {}
            self.nrce_events: list[dict[str, Any]] = []
        self.deferred: set[str] = set()
        self.deferred_time: dict[str, float] = {}
        self.readmit_time: dict[str, float] = {}
        self.readmit_checked: dict[str, float] = {}
        self._conflict_starts: dict[str, list[float]] = {}
        self._pass_proxy: dict[str, float] | None = None
        self._proxy_by_pass: dict[int, dict[str, float]] = {}
        self.parameter_trace: list[dict[str, Any]] = []
        self.passed_hold_time: dict[str, float] = {}
        self.last_plans: dict[str, _Plan] = {}
        self._committed_crossing_pairs: set[tuple[str, str]] = set()
        self.plan_binding: dict[str, list[str]] = {}
        self.occupancy_cache: dict[tuple, tuple[float, float]] = {}
        self.predicted_intrusions: set[tuple[str, str]] = set()
        self._icv_share = 0.0
        from src.control.policy_operators import OperatorSet

        self.operators = OperatorSet()
        self.operators_custom = False
        self.pet_extra: dict[str, float] = {}
        if self.gap_config.policy_operators_path:
            path = Path(self.gap_config.policy_operators_path)
            self.operators = OperatorSet.load(path if path.is_absolute() else self.project_root / path)
            self.operators_custom = True
        self.policy_rules = None
        if self.gap_config.policy_rules_path:
            from src.control.policy_rules import PolicyRules

            path = Path(self.gap_config.policy_rules_path)
            self.policy_rules = PolicyRules.load(path if path.is_absolute() else self.project_root / path)
        if self.gap_config.reciprocal_passby_enabled:
            from collections import Counter
            from src.control.llm_dynamic_row_synthesizer import DynamicRowOperator
            self.reciprocal_stats = Counter()
            self.reciprocal_active = set()
            self.reciprocal_pairs = set()
            self.reciprocal_rush_targets = {}
            path = self.gap_config.dynamic_row_operator_path
            self.dynamic_row_operator = DynamicRowOperator.load(self.project_root / path) if path else DynamicRowOperator()
            self.counterfactual_ranker = None
        self.yield_model = None
        if self.gap_config.yield_model_path:
            from src.control.hdv_yield_model import YieldModel

            path = Path(self.gap_config.yield_model_path)
            self.yield_model = YieldModel(path if path.is_absolute() else self.project_root / path)
        self.occupancy_model = None
        if self.gap_config.occupancy_model_path:
            from src.control.hdv_occupancy_model import OccupancyQuantileModel

            path = Path(self.gap_config.occupancy_model_path)
            self.occupancy_model = OccupancyQuantileModel(
                path if path.is_absolute() else self.project_root / path
            )
        self.rl_policy = None
        self._policy_simulation_clock_validated = False
        self.rl_priority: dict[str, float] = {}
        self.rl_delay: dict[str, float] = {}
        self.rl_entry_reference: dict[str, float] = {}
        self.rl_gate: dict[str, float] = {}
        # Research hook for counterfactual forks: vid -> (p, delta_s, gate) held
        # for the whole branch; empty in every normal run.
        self.rl_override: dict[str, tuple[float, float, float]] = {}
        self.rl_noise: dict[str, np.ndarray] = {}
        self.rl_log: list[tuple] = []
        self._rl_updated = -1.0e9
        self._rl_relations = None
        self._rl_entity_ids: dict[str, int] = {}
        self._rl_lane_ids: dict[str, int] = {}
        if self.gap_config.rl_enabled:
            from src.wmrl.obs import N_FEATURES
            from src.wmrl.policy_runtime import ResidualPolicy

            path = self.gap_config.rl_policy_path
            if path:
                path = Path(path)
                path = path if path.is_absolute() else self.project_root / path
            self.rl_policy = ResidualPolicy(path or None, N_FEATURES, self.gap_config.rl_delay_max_s,
                bilateral=self.gap_config.rl_bilateral_enabled, rush_max_s=self.gap_config.rl_rush_max_s)
            if self.rl_policy.bilateral != self.gap_config.rl_bilateral_enabled:
                raise ValueError("Entity policy requires an explicit bilateral execution configuration")
            if self.rl_policy.recurrent is not None:
                meta=self.rl_policy.meta
                if meta.get('exit_support_schema') is not None:
                    from src.wmrl.exit_support import validate_config
                    validate_config(vars(self.gap_config))
                if meta.get('connection_mapping', 'legacy_index_v1') != self.gap_config.connection_mapping:
                    raise ValueError('Junction connection mapping differs from the trained policy')
                if not np.isclose(self.gap_config.rl_interval_s,meta.get('action_interval_s',1.0)):
                    raise ValueError('Decision interval differs from the trained policy')
                for field in ('control_zone_m','prediction_zone_m'):
                    if field in meta and not np.isclose(getattr(self.gap_config,field),meta[field],rtol=0,atol=1e-6):
                        raise ValueError(f'{field} differs from the trained policy')
                if self.rl_policy.bilateral and (not np.isclose(self.gap_config.rl_delay_max_s,self.rl_policy.delta_max_s)
                    or not np.isclose(self.gap_config.rl_rush_max_s,self.rl_policy.rush_max_s)):
                    raise ValueError('Timing bounds differ from the trained policy')
            self.rl_rng = np.random.default_rng(self.gap_config.rl_seed)
        self.ncf_model = None
        self.ncf_ctx = None
        self.ncf_deadline: dict[str, float] = {}
        self.ncf_trace: list[tuple] = []
        self._ncf_updated = -1.0e9
        if self.gap_config.ncf_model_path:
            from src.control.ncf_model import Context, NCFModel

            path = Path(self.gap_config.ncf_model_path)
            self.ncf_model = NCFModel(path if path.is_absolute() else self.project_root / path)
            self.ncf_ctx = Context({}, version=self.ncf_model.version)
        self.hdv_track_rows: list[tuple] = []
        self.icv_track_rows: list[tuple] = []
        self.yield_pair_rows: list[tuple] = []
        self.hdv_interval_rows: dict[tuple, tuple] = {}
        self._log_intervals_now = False

    # ------------------------------------------------------------------ hooks
    def decide_roadside(self, simulation_time: float, *, libsumo: Any | None = None) -> None:
        if self.supervisor_hook is not None:
            update = self.supervisor_hook.maybe_update(
                simulation_time=simulation_time,
                controller=self,
            )
            if update is not None:
                self.gap_config = update
                self.parameter_trace.append(
                    {"simulation_time": simulation_time, "config": self._config_audit()}
                )

    def _validate_policy_simulation_clock(self, libsumo: Any) -> None:
        if self._policy_simulation_clock_validated:
            return
        policy = self.rl_policy
        if policy is not None and policy.meta.get('policy_kind') in ('entity_graph_kinematic_rssm_v9','entity_graph_bounded_motion_rssm_v10','entity_graph_recorded_clock_rssm_v11','entity_graph_noncooperative_obstacle_rssm_v12','entity_graph_signed_path_progress_rssm_v13'):
            # This version integrates two 0.2s SUMO substeps per 0.4s decision.
            # Checking the decision interval alone cannot establish this contract.
            expected = policy.meta.get('simulator_substep_s')
            actual = float(libsumo.simulation.getDeltaT())  # SUMO returns seconds.
            if expected != .2 or not np.isclose(actual, .2, rtol=0, atol=1e-12):
                raise ValueError('Coupled distance requires the actual SUMO simulator substep to be 0.2s')
        self._policy_simulation_clock_validated = True

    def decide_vehicles(self, simulation_time: float, *, libsumo: Any | None = None) -> None:
        if libsumo is None:
            raise ValueError("ConflictGapController requires libsumo")
        self._validate_policy_simulation_clock(libsumo)
        if self.geometry is None:
            junction = str(self.movement_map.get("sumo_junction_id", "82"))
            self.geometry = _JunctionGeometry(
                project_root=self.project_root,
                movement_map=self.movement_map,
                libsumo=libsumo,
                junction_id=junction,
                swept_footprint_guard=self.gap_config.swept_footprint_guard,
                vehicle_length_m=self.gap_config.vehicle_length_m,
                preconflict_clearance=(max(self.gap_config.conflict_buffer_m,
                                           self.gap_config.hold_overshoot_tolerance_m + 0.05)
                                       if self.gap_config.preconflict_hold_guard else None),
            )
            if self.geometry.swept_footprint_evidence is not None and self.audit_dir is not None:
                self.audit_dir.mkdir(parents=True, exist_ok=True)
                (self.audit_dir / 'swept_footprint_geometry.json').write_text(
                    json.dumps(self.geometry.swept_footprint_evidence, indent=2), encoding='utf-8')
        cfg = self.gap_config
        now = float(simulation_time)
        vehicles = self._vehicles(libsumo)
        self.gap_vehicles = vehicles
        if self.ncf_model is not None:
            self._ncf_update(vehicles, now)
        if cfg.nrce_enabled:
            self._nrce_observe(vehicles, now)
        for vehicle in vehicles.values():
            if vehicle.s >= vehicle.connection.hold_point:
                self.passed_hold_time.setdefault(vehicle.vehicle_id, now)
        self.predicted_intrusions = {
            (h, i)
            for h, i in self.predicted_intrusions
            if h in vehicles and i in vehicles and not vehicles[i].inside
        }
        self._log_intervals_now = cfg.hdv_interval_log and int(round(now * 5)) % 5 == 0
        self.occupancy_cache = {}
        self._proxy_by_pass = {}
        if cfg.hdv_interval_log:
            for v in vehicles.values():
                if v.vehicle_type != "ICV":
                    self.hdv_track_rows.append(
                        (round(now, 1), v.vehicle_id, v.connection.from_lane,
                         v.connection.movement, round(v.s, 2), round(v.speed, 2),
                         round(v.acceleration, 2))
                    )
        self.plans = {}
        self._icv_share = sum(v.vehicle_type == "ICV" for v in vehicles.values()) / max(1, len(vehicles))
        rows: list[dict[str, Any]] = []
        icvs = [v for v in vehicles.values() if v.vehicle_type == "ICV"]
        managed = [
            v
            for v in icvs
            if v.inside or v.distance <= cfg.control_zone_m
        ]
        self.managed_ids = {v.vehicle_id for v in managed}
        if self.rl_policy is not None:
            self._rl_act(vehicles, now)
        if cfg.reciprocal_passby_enabled and cfg.wm_counterfactual_scorer_enabled:
            observer = getattr(self, 'live_dreamer_ranker', None)
            if observer is not None:
                observer.observe(self, vehicles, now, libsumo)
        statutory, base_result, shadow = self._baseline_plans(managed, vehicles, now)
        if cfg.nrce_enabled:
            for vid, proxy in self._proxy_by_pass.get(id(base_result), {}).items():
                if vid in self.admission_proxy_entry and vid not in self.initial_proxy_gap_s:
                    self.initial_proxy_gap_s[vid] = max(0., proxy - self.admission_proxy_entry[vid])
                    self.admission_proxy_entry[vid] = proxy
        if cfg.replan_committed_crossing_pair:
            base_result = self._recover_committed_pair(statutory, base_result, shadow, vehicles, now)
        applied_order = self._apply_promotions(statutory, shadow, now)
        if applied_order is statutory:
            result = base_result
        else:
            result = self._plan_pass(applied_order, vehicles, now)
            if not self._regret_bounded(result, shadow, vehicles, now):
                # The promoted order no longer keeps every vehicle within its
                # regret budget: fall back to the statutory shadow order.
                self.gap_audit.promotions_dropped += len(self.promotions)
                self.promotions = {
                    vid: blocked
                    for vid, blocked in self.promotions.items()
                    if vid in self.managed_ids
                    and self._committed_by_id(vid, vehicles)
                }
                applied_order = self._apply_promotions(statutory, shadow, now, allow_new=False)
                result = (
                    base_result
                    if applied_order is statutory
                    else self._plan_pass(applied_order, vehicles, now)
                )
        if cfg.courtesy_enabled and not cfg.reciprocal_passby_enabled:
            trial = self._try_new_promotion(statutory, applied_order, result, shadow, vehicles, now)
            if trial is not None:
                applied_order, result = trial
        if cfg.ncf_promotion and self.ncf_model is not None:
            trial = self._try_ncf_promotion(statutory, applied_order, result, shadow, vehicles, now)
            if trial is not None:
                applied_order, result = trial
        if cfg.pair_negotiation:
            trial = self._negotiate_pairs(statutory, applied_order, result, shadow, vehicles, now)
            if trial is not None:
                applied_order, result = trial
        if self.arbiter_hook is not None:
            trial = self._arbitrate(statutory, applied_order, result, shadow, vehicles, now)
            if trial is not None:
                applied_order, result = trial
        if cfg.reciprocal_passby_enabled:
            from src.control.reciprocal_passby import choose
            applied_order, result = choose(self, applied_order, result, shadow, vehicles, now)
            if cfg.courtesy_enabled or cfg.reciprocal_courtesy_fallback:
                trial = self._try_new_promotion(statutory, applied_order, result, shadow, vehicles, now)
                if trial is not None:
                    applied_order, result = trial
                    self.reciprocal_stats['courtesy_fallback_accepted'] += 1
        if cfg.reversible_handback:
            readmitted = self._try_readmission(managed, applied_order, result, shadow, vehicles, now)
            if readmitted is not None:
                applied_order, result, shadow, vehicles = readmitted
                self.gap_vehicles = vehicles
        if cfg.native_proxy_adopted_only:
            proxies = self._proxy_by_pass.get(id(result), {})
            self.native_proxy_entry = {vid: proxies[vid] for vid in result if vid in proxies}
        self.plans = {vid: item[0] for vid, item in result.items()}
        cliff_defer: set[str] = set()
        if cfg.cliff_relief and cfg.cliff_veto_s is not None:
            cliff_defer = self._cliff_relief(result, vehicles, now)
            self.plans = {vid: item[0] for vid, item in result.items()}
        self.last_plans = dict(self.plans)
        if cfg.plan_log:
            self.plan_binding = {vid: list(plan.binding_vehicle_ids) for vid, plan in self.plans.items()}
        if cfg.yield_pair_log:
            self._log_yield_pairs(vehicles, now)
        for vehicle in applied_order:
            plan, blockers, certificate, hard_ok = result[vehicle.vehicle_id]
            self.hard_floor_ok[vehicle.vehicle_id] = hard_ok
            shadow_entry = shadow[vehicle.vehicle_id][0].entry_time
            regret = max(0.0, plan.entry_time - shadow_entry)
            reciprocal = cfg.reciprocal_passby_enabled and vehicle.vehicle_id in self.reciprocal_active
            courtesy = vehicle.vehicle_id in self.promotions or reciprocal
            committed = self._committed(vehicle)
            if (cfg.nrce_enabled and cfg.nrce_defer_overdue
                    and self._nrce_can_release(vehicle, vehicles, now)
                    and self._nrce_release_trigger(vehicle, plan, blockers, vehicles)):
                # Handed-back vehicles become NATIVE_ICV in the next observed
                # plan, so later planners do not assume they obey this slot.
                self._defer(vehicle.vehicle_id, now)
                self.nrce_events.append(dict(time=now, vehicle_id=vehicle.vehicle_id,
                    action='defer_overdue', distance=vehicle.distance,
                    online_time_loss_s=self.online_time_loss_s.get(vehicle.vehicle_id, 0.),
                    planned_entry=plan.entry_time, reference=self._nrce_reference(vehicle.vehicle_id)))
                continue
            if (vehicle.vehicle_id in cliff_defer
                    and self._elective_release_allowed(vehicle, plan, blockers, vehicles, now)):
                self._defer(vehicle.vehicle_id, now)
                self.gap_audit.cliff_reliefs += 1
                continue
            if self.operators_custom:
                base = self._operator_features(vehicle, plan, blockers, vehicles, now)
                extra = self._operator_extra_features(vehicle, base, vehicles, now)
                defer_request, _readmit, pet = self.operators.modulate(base, extra, regret)
                self.pet_extra[vehicle.vehicle_id] = pet
                if (
                    defer_request
                    and not committed
                    and not vehicle.inside
                    and not courtesy
                    and vehicle.distance >= 5.0
                    and self._handback_allowed(vehicle, vehicles, now)
                    and self._elective_release_allowed(vehicle, plan, blockers, vehicles, now)
                ):
                    self._defer(vehicle.vehicle_id, now)
                    self.gap_audit.operator_deferrals += 1
                    continue
            gate = self.rl_gate.get(vehicle.vehicle_id, 0.0) if cfg.rl_gate_enabled else 0.0
            if (
                gate > 0.5
                and not committed
                and not vehicle.inside
                and not courtesy
                and vehicle.distance >= 5.0
                and self._handback_allowed(vehicle, vehicles, now)
                    and self._elective_release_allowed(vehicle, plan, blockers, vehicles, now)
            ):
                self._defer(vehicle.vehicle_id, now)
                self.gap_audit.rl_deferrals += 1
                continue
            if (
                cfg.native_deferral_enabled
                and not committed
                and not vehicle.inside
                and not courtesy
                and cfg.native_deferral_minimum_distance_m <= vehicle.distance <= cfg.native_deferral_maximum_distance_m
                and plan.entry_time - self.native_proxy_entry.get(vehicle.vehicle_id, math.inf)
                > cfg.native_deferral_threshold_s + cfg.native_service_delay_s
                and self._handback_allowed(vehicle, vehicles, now)
                    and self._elective_release_allowed(vehicle, plan, blockers, vehicles, now)
            ):
                # Native SUMO is predicted to serve this vehicle clearly
                # earlier: stop intervening (sticky) and let SUMO drive it.
                if gate < -0.5:
                    self.gap_audit.rl_vetoes += 1
                else:
                    self._defer(vehicle.vehicle_id, now)
                    self.gap_audit.native_deferrals += 1
                    continue
            if (
                self.policy_rules is not None
                and not committed
                and not vehicle.inside
                and not courtesy
                and self.policy_rules.should_defer(
                    self._policy_features(vehicle, plan, blockers, vehicles, now)
                )
                and self._handback_allowed(vehicle, vehicles, now)
                    and self._elective_release_allowed(vehicle, plan, blockers, vehicles, now)
            ):
                if gate < -0.5:
                    self.gap_audit.rl_vetoes += 1
                else:
                    self._defer(vehicle.vehicle_id, now)
                    self.gap_audit.policy_deferrals += 1
                    continue
            state = self.state_by_vehicle.get(vehicle.vehicle_id)
            if (
                cfg.stopped_release_after_s is not None
                and not committed
                and not vehicle.inside
                and not courtesy
                and vehicle.speed < 0.1
                and vehicle.distance < cfg.stopped_release_distance_m
                and float(getattr(state, "waiting_time", 0.0) or 0.0) >= cfg.stopped_release_after_s
                and plan.entry_time > now + cfg.stopped_release_min_slot_s
                and self._handback_allowed(vehicle, vehicles, now)
                    and self._elective_release_allowed(vehicle, plan, blockers, vehicles, now)
            ):
                self._defer(vehicle.vehicle_id, now)
                self.gap_audit.stopped_releases += 1
                continue
            standstill = bool(
                not vehicle.inside
                and vehicle.speed < 0.1
                and vehicle.planning_hold - vehicle.s < 1.5
                and plan.entry_time > now + 1.0
                and blockers
                and all(
                    vehicles[b].speed < 0.1 for b in blockers if b in vehicles
                )
            )
            if standstill:
                self.standstill_release.add(vehicle.vehicle_id)
                self.gap_audit.standstill_releases += 1
            else:
                self.standstill_release.discard(vehicle.vehicle_id)
            if certificate and (
                vehicle.inside or vehicle.distance <= cfg.certificate_activation_distance_m
            ):
                self.certified.add(vehicle.vehicle_id)
            elif (
                committed
                and vehicle.vehicle_id in self.committed_certified
                and not (cfg.certificate_keep_needs_unstoppable and self._can_stop_before_conflict(vehicle))
            ):
                # Keep a certificate once the vehicle can no longer stop; SUMO
                # still respects foes already inside the junction.
                self.gap_audit.committed_without_certificate_steps += int(not certificate)
                self.certified.add(vehicle.vehicle_id)
            else:
                if (
                    cfg.certificate_keep_needs_unstoppable
                    and vehicle.vehicle_id in self.committed_certified
                    and not certificate
                ):
                    self.gap_audit.stale_certificates_dropped += 1
                    self.committed_certified.discard(vehicle.vehicle_id)
                self.certified.discard(vehicle.vehicle_id)
            if committed and vehicle.vehicle_id in self.certified:
                self.committed_certified.add(vehicle.vehicle_id)
            self.gap_audit.planned_icv_steps += 1
            self.gap_audit.maximum_order_regret_s = max(
                self.gap_audit.maximum_order_regret_s, regret
            )
            delayed = plan.entry_time > plan.free_flow_entry_time + 0.25
            self.gap_audit.delayed_plan_steps += int(delayed)
            self.gap_audit.stop_plan_steps += int(plan.entry_speed <= 0.1 and not vehicle.inside)
            self.gap_audit.infeasible_plan_steps += int(not plan.feasible)
            mode = (
                ControlMode.RULE_ENTER
                if vehicle.vehicle_id in self.certified
                else ControlMode.SUMO_NATIVE
            )
            if vehicle.vehicle_id in self.certified:
                self.gap_audit.certified_steps += 1
                self.gap_audit.certified_vehicle_ids.add(vehicle.vehicle_id)
                self.crossing_authorized_vehicle_ids.add(vehicle.vehicle_id)
                self.execution_right_vehicle_ids.add(vehicle.vehicle_id)
            rows.append(
                {
                    "simulation_time": now,
                    "vehicle_id": vehicle.vehicle_id,
                    "vehicle_type": "ICV",
                    "movement_id": vehicle.connection.movement,
                    "control_mode": mode.value,
                    # Authorized = released to cross now (not merely a
                    # certified future slot while waiting).
                    "crossing_authorized": bool(
                        vehicle.vehicle_id in self.certified
                        and (vehicle.inside or plan.entry_time <= now + 1.0)
                    ),
                    "inside_conflict_zone": vehicle.inside,
                    "distance_to_stop_line": vehicle.distance,
                    "speed": vehicle.speed,
                    "planned_entry_time": round(plan.entry_time, 3),
                    "free_flow_entry_time": round(plan.free_flow_entry_time, 3),
                    "planned_entry_speed": round(plan.entry_speed, 3),
                    "planned_next_speed": round(plan.next_speed, 3),
                    "commanded_speed": None,
                    "speed_command_status": "not_sent",
                    "plan_feasible": plan.feasible,
                    "certificate": certificate,
                    "committed": committed,
                    "courtesy_insertion": courtesy,
                    "shadow_entry_time": round(shadow_entry, 3),
                    "order_regret_s": round(regret, 3),
                    "precedence_vehicle_ids": json.dumps(sorted(blockers)),
                    "binding_vehicle_ids": self.plan_binding.get(vehicle.vehicle_id, []),
                    "rl_requested_shift_s": self.rl_delay.get(vehicle.vehicle_id, 0.0),
                    "rl_entry_reference_time": self.rl_entry_reference.get(vehicle.vehicle_id),
                    "rl_delay_reference": cfg.rl_delay_reference,
                }
            )
            self.previous_control_modes[vehicle.vehicle_id] = mode
        if cfg.reciprocal_passby_enabled:
            for row in rows:
                followers = self._followers(vehicles[row['vehicle_id']], vehicles)
                row['reciprocal_selected'] = row['vehicle_id'] in self.reciprocal_active
                row['reciprocal_icv_followers'] = sum(v.vehicle_type == 'ICV' for v in followers)
                row['reciprocal_hdv_followers'] = sum(v.vehicle_type != 'ICV' for v in followers)
        self._current_control_rows = rows
        if cfg.plan_log:
            self.plan_log_rows.extend(rows)
        self.rows["control_modes"].extend(rows)
        self.rows["safety_decisions"].extend(
            {
                "simulation_time": now,
                "vehicle_id": row["vehicle_id"],
                "failed_checks": json.dumps([] if row["certificate"] else ["certificate"]),
            }
            for row in rows
        )

    def execute(self, libsumo: Any, simulation_time: float) -> None:
        managed_ids = {row["vehicle_id"] for row in self._current_control_rows}
        for vehicle_id in tuple(self.commanded - managed_ids):
            released = self._release(libsumo, vehicle_id)
            if self.gap_config.plan_log:
                self.speed_release_rows.append({
                    "simulation_time": simulation_time,
                    "vehicle_id": vehicle_id,
                    "commanded_speed": -1.0 if released else None,
                    "speed_command_status": "accepted" if released else "failed",
                    "speed_mode_bits": self.speed_modes.get(vehicle_id),
                })
        for row in self._current_control_rows:
            vehicle_id = row["vehicle_id"]
            plan = self.plans.get(vehicle_id)
            if plan is None:
                continue
            vehicle = self.gap_vehicles.get(vehicle_id)
            at_internal_junction = bool(
                vehicle is not None
                and vehicle.connection.hold_point > 0.0
                and vehicle.s < vehicle.connection.hold_point + 0.5
            )
            certified_pass = bool(
                self.gap_config.internal_certified_icv_pass
                and at_internal_junction
                and row["certificate"]
                and self._internal_foes_certified(vehicle_id)
            )
            if vehicle_id in self.certified and at_internal_junction and not certified_pass:
                # SUMO's internal-junction foe rule stays active for slow
                # left-turners at their waiting position.
                mode = SPEED_MODE_COMMITTED_FALLBACK
                if (
                    self.gap_config.internal_wait_native_rules
                    and vehicle is not None
                    and vehicle.s >= vehicle.connection.hold_point - 2.0
                ):
                    # Mode 23 respects only foes already inside the junction;
                    # leaving the wait position ahead of an approaching foe is
                    # an SSM collision (TTC 0) at seeds 1042/1047.  Near the
                    # wait position SUMO's full rules decide when to go.
                    mode = SPEED_MODE_NATIVE
            elif vehicle_id in self.certified and (
                row["certificate"] or self.hard_floor_ok.get(vehicle_id, False)
            ):
                mode = SPEED_MODE_CERTIFIED
            elif vehicle_id in self.certified:
                mode = SPEED_MODE_COMMITTED_FALLBACK
            else:
                mode = SPEED_MODE_NATIVE
            if self.gap_config.observed_occupancy_guard:
                # SUMO bit 5 has inverted semantics: zero retains protection
                # against foes already inside. The CGC still schedules arrivals.
                mode &= ~(1 << 5)
            self._set_speed_mode(libsumo, vehicle_id, mode)
            row["speed_mode_bits"] = self.speed_modes.get(vehicle_id)
            cap = None if certified_pass else self._internal_junction_cap(vehicle_id)
            hdv_cap = self._in_junction_hdv_cap(vehicle_id, simulation_time)
            if hdv_cap is not None:
                cap = hdv_cap if cap is None else min(cap, hdv_cap)
                # Keep native internal-foe protection as a second safety layer.
                mode &= ~(1 << 5)
                self._set_speed_mode(libsumo, vehicle_id, mode)
                row["speed_mode_bits"] = self.speed_modes.get(vehicle_id)
                row["in_junction_hdv_cap"] = hdv_cap
            try:
                past_hold = plan.entry_time <= simulation_time + 1.0e-6 and plan.free_flow_entry_time <= simulation_time + 1.0e-6
                if vehicle_id in self.standstill_release or past_hold or (
                    plan.entry_time <= plan.free_flow_entry_time + 0.05
                    and plan.entry_speed > 0.1
                ):
                    speed = -1.0
                else:
                    speed = self._staged_speed(row, plan)
                if (self.gap_config.reciprocal_passby_enabled
                        and vehicle_id in self.reciprocal_active
                        and plan.feasible and not past_hold and vehicle_id not in self.standstill_release):
                    # Stage upstream speed even before the entry certificate.
                    # The unchanged mode ladder above retains SUMO safety rules.
                    speed = plan.next_speed
                if (self.gap_config.nrce_enabled and not self.gap_config.nrce_defer_overdue and vehicle is not None
                        and self._nrce_can_release(vehicle, self.gap_vehicles, simulation_time)):
                    # Keep statutory ROW, turn limits and internal caps. Only
                    # remove an elective longitudinal hold without obligations.
                    reference = self._nrce_reference(vehicle_id)
                    row['nrce_online_time_loss_s'] = self.online_time_loss_s.get(vehicle_id, 0.)
                    row['nrce_reference_entry'] = reference
                    row['nrce_excess_plan_s'] = plan.entry_time - reference
                    if self._nrce_release_trigger(vehicle, plan, plan.binding_vehicle_ids, self.gap_vehicles):
                        speed = -1.0
                        row['nrce_release'] = True
                if vehicle is not None and not past_hold and vehicle_id not in self.standstill_release:
                    turn_cap = _turn_speed_cap(
                        plan.hold_point - vehicle.s, plan.speed_limit, self.gap_config.maximum_speed_mps,
                        self.gap_config.plan_deceleration_mps2, float(self.timing.vehicle_decision_interval),
                    )
                    if turn_cap is not None:
                        speed = turn_cap if speed < 0.0 else min(speed, turn_cap)
                if cap is not None:
                    speed = cap if speed < 0.0 else min(speed, cap)
                libsumo.vehicle.setSpeed(vehicle_id, float(speed))
                # -1 releases longitudinal speed while the SUMO right-of-way mode is independent.
                row["commanded_speed"] = float(speed)
                row["speed_command_status"] = "accepted"
                self.commanded.add(vehicle_id)
            except Exception:
                row["commanded_speed"] = None
                row["speed_command_status"] = "failed"
                self.commanded.discard(vehicle_id)
        self._execute_native_hdv_guards(libsumo, simulation_time, managed_ids)
        from src.control.execution_authority import enforce_guard_authority
        enforce_guard_authority(self, libsumo)

    def _execute_native_hdv_guards(self, libsumo: Any, now: float, managed_ids: set[str]) -> None:
        """Physical safety survives an elective handback to native ICV driving.

        NATIVE_ICV is an ICV scheduling state, not an HDV. These caps retain
        native right of way and end immediately when the physical threat ends.
        They do not admit the vehicle to a reservation or change its priority.
        """
        previous = getattr(self, '_native_hdv_guarded', set())
        active = set()
        for vehicle in self.gap_vehicles.values():
            if vehicle.vehicle_type not in ('ICV', 'NATIVE_ICV') or vehicle.vehicle_id in managed_ids:
                continue
            cap = self._in_junction_hdv_cap(vehicle.vehicle_id, now)
            if cap is None:
                continue
            row = dict(simulation_time=now, vehicle_id=vehicle.vehicle_id, vehicle_type='ICV',
                       movement_id=vehicle.connection.movement, speed=vehicle.speed,
                       distance_to_stop_line=vehicle.distance, inside_conflict_zone=vehicle.inside,
                       control_mode='HDV_CONFLICT_GUARD', in_junction_hdv_cap=cap,
                       committed=False, certificate=False, plan_feasible=False,
                       junction_priority_override=False, sumo_native_arbitration=True)
            self._set_speed_mode(libsumo, vehicle.vehicle_id, SPEED_MODE_NATIVE)
            row['speed_mode_bits'] = self.speed_modes.get(vehicle.vehicle_id)
            try:
                libsumo.vehicle.setSpeed(vehicle.vehicle_id, float(cap))
                row.update(commanded_speed=float(cap), speed_command_status='accepted')
                active.add(vehicle.vehicle_id)
            except Exception:
                row.update(commanded_speed=None, speed_command_status='failed')
            self._current_control_rows.append(row)
            self.rows['control_modes'].append(row)
        for vehicle_id in previous - active - managed_ids:
            try:
                libsumo.vehicle.setSpeed(vehicle_id, -1.0)
            except Exception:
                pass  # disappeared between observation and command
        self._native_hdv_guarded = active

    def observe(self, **kwargs: Any) -> None:
        before_inside = {
            vid for vid, state in self.state_by_vehicle.items() if state.inside_target_junction
        }
        super().observe(**kwargs)
        for state in kwargs.get("vehicle_states", ()):
            if (
                state.vehicle_type == "ICV"
                and state.inside_target_junction
                and state.vehicle_id not in before_inside
                and state.vehicle_id not in self.gap_audit.entered_vehicle_ids
            ):
                self.gap_audit.entered_vehicle_ids.add(state.vehicle_id)
                if state.vehicle_id in self.certified:
                    self.gap_audit.certified_entries += 1
                else:
                    self.gap_audit.native_entries += 1
        for vehicle_id in tuple(self.promotions):
            state = self.state_by_vehicle.get(vehicle_id)
            if state is None or state.inside_target_junction:
                self.promotions.pop(vehicle_id, None)
                self.promotion_budgets.pop(vehicle_id, None)
        for vehicle_id in kwargs.get("arrived", ()):
            self.certified.discard(vehicle_id)
            self.committed_certified.discard(vehicle_id)
            self.commanded.discard(vehicle_id)
            self.speed_modes.pop(vehicle_id, None)
            self.speed_factors.pop(vehicle_id, None)
            self.deferred.discard(vehicle_id)
            self.deferred_time.pop(vehicle_id, None)
            self.readmit_time.pop(vehicle_id, None)
            self.readmit_checked.pop(vehicle_id, None)
            self.native_proxy_entry.pop(vehicle_id, None)
            self.passed_hold_time.pop(vehicle_id, None)
            if self.gap_config.nrce_enabled:
                for data in (self.online_time_loss_s, self.initial_proxy_gap_s,
                             self.admission_proxy_entry, self.admission_ncf_deadline, self._nrce_observation):
                    data.pop(vehicle_id, None)

    def _config_audit(self):
        result = asdict(self.gap_config)
        if not self.gap_config.icv_dynamic_row_enabled:
            for key in tuple(result):
                if key.startswith("icv_dynamic_"): result.pop(key)
        if not self.gap_config.nrce_two_regime:
            for key in ('nrce_two_regime', 'nrce_max_release_distance_m', 'nrce_loss_trigger_s',
                        'nrce_promotion_trigger_s', 'nrce_deadline_budget_s'):
                result.pop(key)
        if not self.gap_config.nrce_enabled:
            for key in ('nrce_enabled', 'nrce_budget_s', 'nrce_release_uncertified', 'nrce_defer_overdue',
                        'nrce_upstream_cliff_guard'):
                result.pop(key)
            result.pop('nrce_readmit_free_slot')
        for key in ('cliff_include_icv_waiters', 'reciprocal_upstream_precommit'):
            if not result[key]: result.pop(key)
        if not self.gap_config.reciprocal_passby_enabled:
            for key in ('reciprocal_passby_enabled', 'reciprocal_window_s', 'reciprocal_max_rush_s',
                        'reciprocal_max_yield_s', 'reciprocal_min_entry_speed_mps',
                        'reciprocal_min_net_benefit_s', 'reciprocal_courtesy_fallback',
                        'reciprocal_hdv_intrusion_guard', 'dynamic_row_operator_path',
                        'wm_counterfactual_scorer_enabled', 'wm_candidate_margin', 'wm_seconds_weight',
                        'wm_net_benefit_relax_s', 'reciprocal_explore_prob', 'reciprocal_explore_seed'):
                result.pop(key)
        return result

    def collect_metrics(self) -> dict[str, Any]:
        metrics = super().collect_metrics()
        metrics["conflict_gap_audit"] = self.gap_audit.to_json()
        metrics["conflict_gap_config"] = self._config_audit()
        return metrics

    def finalize(self, simulation_time: float) -> None:
        super().finalize(simulation_time)
        if self.audit_dir is not None:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
            if self.gap_config.nrce_enabled:
                (self.audit_dir / 'nrce_events.json').write_text(json.dumps(self.nrce_events, indent=2)+'\n')
            payload = {
                "schema_version": "conflict_gap_audit_v1",
                "audit": self.gap_audit.to_json(),
                "config": self._config_audit(),
                "parameter_trace": self.parameter_trace,
            }
            if self.gap_config.reciprocal_passby_enabled:
                payload['reciprocal_passby'] = dict(self.reciprocal_stats)
            if self.supervisor_hook is not None and hasattr(self.supervisor_hook, "audit"):
                payload["supervisor"] = self.supervisor_hook.audit()
            if self.arbiter_hook is not None:
                payload["arbiter"] = self.arbiter_hook.audit()
            if self.policy_rules is not None:
                payload["policy_rules"] = dict(self.policy_rules.fired)
            if self.operators_custom:
                payload["operators"] = self.operators.audit()
            if self.rl_log:
                n = len(self.rl_log)
                ids = sorted({vid for row in self.rl_log for vid in row[3]})
                index = {vid: i for i, vid in enumerate(ids)}
                vid_arr = np.full((n, len(self.rl_log[0][2])), -1, np.int32)
                for t, row in enumerate(self.rl_log):
                    for k, vid in enumerate(row[3]):
                        vid_arr[t, k] = index[vid]
                np.savez_compressed(
                    self.audit_dir / "rl_transitions.npz",
                    time=np.array([r[0] for r in self.rl_log], np.float32),
                    tokens=np.stack([r[1] for r in self.rl_log]),
                    mask=np.stack([r[2] for r in self.rl_log]),
                    vid=vid_arr,
                    movement=np.stack([r[4] for r in self.rl_log]),
                    action=np.stack([r[5] for r in self.rl_log]),
                    action_mean=np.stack([r[6] for r in self.rl_log]),
                    controllable=np.stack([r[7] for r in self.rl_log]),
                    lane=np.stack([r[8] for r in self.rl_log]),
                )
                from src.wmrl.graph import geometry_contract
                (self.audit_dir / 'rl_contract.json').write_text(json.dumps(dict(
                    schema='entity_replay_v2', execution_schema='cgc_bilateral_v2', interval_s=self.gap_config.rl_interval_s,
                    bilateral=self.rl_policy.bilateral, delay_max_s=self.rl_policy.delta_max_s,
                    rush_max_s=self.rl_policy.rush_max_s, lane_ids=self._rl_lane_ids,
                    control_zone_m=self.gap_config.control_zone_m,prediction_zone_m=self.gap_config.prediction_zone_m,
                    connection_mapping=self.gap_config.connection_mapping,
                    geometry_sha256=geometry_contract()['sha256']))+'\n')
                (self.audit_dir / "rl_vehicle_ids.json").write_text(json.dumps(ids) + "\n", encoding="utf-8")
            if self.ncf_ctx is not None:
                (self.audit_dir / "ncf_records.json").write_text(
                    json.dumps({"records": self.ncf_ctx.rec, "deadlines": self.ncf_trace}) + "\n", encoding="utf-8"
                )
            if self.plan_log_rows:
                with (self.audit_dir / "plan_log.jsonl").open("w", encoding="utf-8") as fh:
                    for row in self.plan_log_rows:
                        fh.write(json.dumps(row) + "\n")
            if self.speed_release_rows:
                with (self.audit_dir / "speed_releases.jsonl").open("w", encoding="utf-8") as fh:
                    for row in self.speed_release_rows:
                        fh.write(json.dumps(row) + "\n")
            if self.hdv_track_rows:
                import csv

                with (self.audit_dir / "hdv_tracks.csv").open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(("t", "vehicle_id", "from_lane", "movement", "s", "speed", "accel"))
                    writer.writerows(self.hdv_track_rows)
                with (self.audit_dir / "hdv_intervals.csv").open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(
                        ("t", "vehicle_id", "s_point", "ego_id", "buffer", "merge", "start", "end",
                         "used_start", "used_end")
                        + tuple(f"f_{name}" for name in FEATURE_NAMES)
                    )
                    for key, value in self.hdv_interval_rows.items():
                        writer.writerow(key + value)
            if self.yield_pair_rows:
                import csv

                with (self.audit_dir / "icv_tracks.csv").open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(("t", "vehicle_id", "s", "speed"))
                    writer.writerows(self.icv_track_rows)
                with (self.audit_dir / "yield_pairs.csv").open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(("t", "hdv_id", "icv_id", "hdv_target_s", "icv_target_s")
                                    + tuple(f"f_{n}" for n in YIELD_FEATURE_NAMES))
                    writer.writerows(self.yield_pair_rows)
            (self.audit_dir / "conflict_gap_audit.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

    # ------------------------------------------------ regret-certified order
    def _priority_planner_copy(self):
        """Isolate speculative planning while retaining this tick's observed state."""
        probe = copy(self)
        probe.predicted_intrusions = self.predicted_intrusions.copy()
        probe.occupancy_cache = self.occupancy_cache.copy()
        probe.rl_entry_reference = self.rl_entry_reference.copy()
        probe.native_proxy_entry = self.native_proxy_entry.copy()
        probe.gap_audit = copy(self.gap_audit)
        probe.promotions = self.promotions.copy()
        probe._proxy_by_pass = {}
        probe._pass_proxy = None
        probe.plan_binding = {}
        probe._log_intervals_now = False
        return probe

    def _baseline_plans(self, managed, vehicles, now, *, record=True):
        requested = self._planning_order(managed, now)
        if self.gap_config.icv_dynamic_row_enabled:
            reference = self._dynamic_statutory_order
            shadow = self._priority_planner_copy()._plan_pass(reference, vehicles, now)
            if requested == reference:
                adopted = self._plan_pass(requested, vehicles, now)
                return requested, adopted, adopted
            trial = self._priority_planner_copy()._plan_pass(requested, vehicles, now)
            from src.control.reciprocal_passby import dynamic_order_safe
            if not dynamic_order_safe(self, requested, trial, shadow, vehicles, now):
                # Fail closed for this tick. No HDV forecast or certificate is bypassed.
                requested = reference
            adopted = self._plan_pass(requested, vehicles, now)
            return requested, adopted, adopted
        if self.gap_config.rl_priority_order == 'neutral_regret_v2' and self.rl_priority:
            neutral = self._arrival_bounded_order(managed, now, self.statutory_rank, neutral_only=True)
            if neutral != requested:
                # Both plans retain the same timing requests, commitments, forecasts
                # and PET certificates. Only the learned priority ordering changes.
                shadow = self._priority_planner_copy()._plan_pass(neutral, vehicles, now)
                trial = self._priority_planner_copy()._plan_pass(requested, vehicles, now)
                accepted = self._regret_bounded(trial, shadow, vehicles, now, protect_all=True)
                if record:
                    self.gap_audit.rl_priority_reorders_tested += 1
                    self.gap_audit.rl_priority_reorders_rejected += int(not accepted)
                selected = requested if accepted else neutral
                adopted = self._plan_pass(selected, vehicles, now)
                return selected, adopted, shadow if accepted else adopted
        adopted = self._plan_pass(requested, vehicles, now)
        return requested, adopted, adopted

    def _recover_committed_pair(self, order, base, shadow, vehicles, now):
        """Recompute a lost certificate when a formerly yielding ICV becomes committed."""
        dt = float(self.timing.vehicle_decision_interval)
        previous = {row["vehicle_id"]: row for row in getattr(self, "_current_control_rows", ())
                    if abs(now - row["simulation_time"] - dt) < 1e-5}
        newly_bound = set()
        for follower_id, previous_plan in self.last_plans.items():
            follower = previous.get(follower_id)
            if follower is None or follower["committed"]:
                continue
            for leader_id in previous_plan.binding_vehicle_ids:
                leader = previous.get(leader_id)
                if leader and leader["committed"] and leader["certificate"] and leader["plan_feasible"]:
                    newly_bound.add((leader_id, follower_id))

        ongoing = set()
        candidates = []
        position = {v.vehicle_id: i for i, v in enumerate(order)}
        for pair in self._committed_crossing_pairs | newly_bound:
            leader_id, follower_id = pair
            if leader_id not in base or follower_id not in base:
                continue
            leader, follower = vehicles[leader_id], vehicles[follower_id]
            if (leader.vehicle_type != "ICV" or follower.vehicle_type != "ICV"
                    or not self._committed(leader) or not self._committed(follower)
                    or not self.geometry.yields(follower.connection, leader.connection)
                    or self.geometry.yields(leader.connection, follower.connection)):
                continue
            conflicts = self.geometry.conflicts.get((leader.connection.from_lane, follower.connection.from_lane), ())
            if not any(leader.s <= here + extent + self.gap_config.vehicle_length_m and follower.s < there - other_extent
                       for here, there, _, extent, other_extent in conflicts):
                continue
            if pair in self._committed_crossing_pairs:
                ongoing.add(pair)
            plan, blockers, certificate, _ = base[leader_id]
            if not plan.feasible and not certificate and follower_id in blockers and position[leader_id] < position[follower_id]:
                candidates.append(pair)
        self._committed_crossing_pairs = ongoing
        # Overlapping repairs need a joint feasibility proof; preserve the original solver result.
        if len(candidates) != 1:
            return base

        leader_id, follower_id = candidates[0]
        leader, follower = vehicles[leader_id], vehicles[follower_id]
        first, second = position[leader_id], position[follower_id]
        compute_order = list(order)
        compute_order[first], compute_order[second] = compute_order[second], compute_order[first]
        probe = self._priority_planner_copy()
        trial = probe._plan_pass(compute_order, vehicles, now)
        self.gap_audit.committed_pair_replans_tested += 1
        if not all(trial[key][0].feasible and trial[key][2] and trial[key][3] for key in (leader_id, follower_id)):
            return base
        if any((was_certified and not trial[key][2]) or (was_hard_ok and not trial[key][3])
               for key, (_, _, was_certified, was_hard_ok) in base.items()):
            return base
        if not (probe._regret_bounded(trial, base, vehicles, now, protect_all=True)
                and probe._regret_bounded(trial, shadow, vehicles, now, protect_all=True)):
            return base
        if not self._clears_before_yielding_vehicle(leader, follower, trial, now):
            return base
        chosen = self._plan_pass(compute_order, vehicles, now)
        if chosen != trial:
            return self._plan_pass(order, vehicles, now)
        self._committed_crossing_pairs.add((leader_id, follower_id))
        self.gap_audit.committed_pair_replans_accepted += 1
        return chosen

    def _clears_before_yielding_vehicle(self, leader, follower, plans, now):
        """Test the legal crossing order against each remaining swept conflict and its full PET."""
        cfg = self.gap_config
        leader_plan = plans[leader.vehicle_id][0]
        slower = replace(leader_plan, acceleration=leader_plan.acceleration * cfg.certificate_acceleration_factor)
        follower_plan = plans[follower.vehicle_id][0]
        checked = False
        for here, there, merge, extent, other_extent in self.geometry.conflicts.get(
                (leader.connection.from_lane, follower.connection.from_lane), ()):
            cleared_position = here + extent + cfg.vehicle_length_m
            if leader.s > cleared_position:
                continue
            arrival_position = there - other_extent
            if follower.s >= arrival_position:
                return False
            margin = cfg.merge_headway_s if merge else cfg.pet_icv_s
            gap = follower_plan.time_at(arrival_position, now, follower) - slower.time_at(cleared_position, now, leader)
            if not math.isfinite(gap) or gap < margin:
                return False
            checked = True
        return checked

    def _plan_pass(
        self, order: Sequence[_Vehicle], vehicles: Mapping[str, _Vehicle], now: float
    ) -> dict[str, tuple[_Plan, set[str], bool, bool]]:
        self.plans = {}
        result: dict[str, tuple[_Plan, set[str], bool, bool]] = {}
        if self.gap_config.native_proxy_adopted_only:
            self._pass_proxy = {}
        for vehicle in order:
            plan, blockers, certificate, hard_ok = self._plan_vehicle(vehicle, vehicles, now)
            self.plans[vehicle.vehicle_id] = plan
            result[vehicle.vehicle_id] = (plan, blockers, certificate, hard_ok)
        if self._pass_proxy is not None:
            self._proxy_by_pass[id(result)] = self._pass_proxy
            self._pass_proxy = None
        return result

    def _committed_by_id(self, vehicle_id: str, vehicles: Mapping[str, _Vehicle]) -> bool:
        vehicle = vehicles.get(vehicle_id)
        return vehicle is not None and self._committed(vehicle)

    def _apply_promotions(
        self,
        statutory: list[_Vehicle],
        shadow: Mapping[str, tuple[_Plan, set[str], bool, bool]],
        now: float,
        *,
        allow_new: bool = True,
        extra: tuple[str, frozenset[str]] | None = None,
    ) -> list[_Vehicle]:
        del shadow, now, allow_new
        promotions = dict(self.promotions)
        if extra is not None:
            promotions[extra[0]] = extra[1]
        promotions = {
            vid: frozenset(b for b in blocked if b in self.managed_ids)
            for vid, blocked in promotions.items()
            if vid in self.managed_ids
        }
        promotions = {vid: blocked for vid, blocked in promotions.items() if blocked}
        if not promotions:
            self.promotions = {
                vid: b for vid, b in self.promotions.items() if vid in self.managed_ids
            }
            return statutory
        order = list(statutory)
        for vid, blocked in sorted(promotions.items()):
            ids = [v.vehicle_id for v in order]
            if vid not in ids:
                continue
            positions = [ids.index(b) for b in blocked if b in ids]
            target = min(positions, default=None)
            current = ids.index(vid)
            if target is None or current < target:
                continue
            vehicle = order.pop(current)
            order.insert(target, vehicle)
        return order

    def _regret_bounded(
        self,
        result: Mapping[str, tuple[_Plan, set[str], bool, bool]],
        shadow: Mapping[str, tuple[_Plan, set[str], bool, bool]],
        vehicles: Mapping[str, _Vehicle] | None = None,
        now: float | None = None,
        *,
        protect_all: bool = False,
    ) -> bool:
        if (
            self.gap_config.cliff_veto_s is not None
            and vehicles is not None
            and now is not None
            and self._creates_cliff(result, shadow, vehicles, now)
        ):
            self.gap_audit.cliff_vetoes += 1
            return False
        budget = self.gap_config.courtesy_max_delay_s if protect_all else max(
            [self.gap_config.courtesy_max_delay_s]
            + [b for vid, b in self.promotion_budgets.items() if vid in self.promotions]
        )
        for vid, (plan, _b, _c, _h) in result.items():
            base = shadow.get(vid)
            if base is None:
                continue
            if not protect_all and vid in self.promotions:
                continue
            if plan.entry_time - base[0].entry_time > budget + 1.0e-6:
                if (
                    not protect_all and self.gap_config.ncf_deadline_budget
                    and vid in self.ncf_deadline
                    and plan.entry_time <= self.ncf_deadline[vid]
                ):
                    continue
                return False
            if base[0].feasible and not plan.feasible:
                return False
        return True

    # ------------------------------------- hand-back safety and gap cliffs
    def _can_stop_before_conflict(self, vehicle: _Vehicle) -> bool:
        """Full braking (4.5 m/s^2, 0.2 s reaction) stops before the next conflict point."""

        assert self.geometry is not None
        lane = vehicle.connection.from_lane
        starts = self._conflict_starts.get(lane)
        if starts is None:
            starts = sorted(
                s - b for (a, _other), points in self.geometry.conflicts.items() if a == lane for s, _o, _m, b, _bo in points
            )
            self._conflict_starts[lane] = starts
        ahead = [p for p in starts if p > vehicle.s + 0.1]
        if not ahead:
            return False
        stop = vehicle.speed * vehicle.speed / (2.0 * 4.5) + 0.2 * vehicle.speed + 0.3
        return ahead[0] - vehicle.s > stop

    def _defer(self, vehicle_id: str, now: float) -> None:
        self.deferred.add(vehicle_id)
        self.deferred_time[vehicle_id] = now

    def _nrce_observe(self, vehicles, now):
        """Integrate observed loss, never a measured native counterfactual.

        Previous speed integrates the elapsed observation interval. The first
        reference and NCF prediction are stored once and never slide forward.
        """
        cfg = self.gap_config
        for vid, v in vehicles.items():
            if v.vehicle_type != 'ICV' or v.inside or v.distance > cfg.control_zone_m:
                continue
            if vid not in self._nrce_observation:
                ref = max(.1, min(cfg.maximum_speed_mps, max(v.speed, v.connection.speed_limit)))
                self.online_time_loss_s[vid] = 0.
                self.admission_proxy_entry[vid] = now + _approach_free_time(
                    max(0., v.planning_hold-v.s), v.speed, cfg.icv_max_acceleration_mps2,
                    cfg.plan_deceleration_mps2, ref, self._inside_limit(v))
                self._nrce_observation[vid] = (now, v.speed, ref)
            t, speed, ref = self._nrce_observation[vid]
            if now < t: raise ValueError('NRCE observation clock moved backwards')
            self.online_time_loss_s[vid] += (now-t) * max(0., 1.-speed/ref)
            self._nrce_observation[vid] = (now, v.speed, ref)
            if vid in self.ncf_deadline:
                self.admission_ncf_deadline.setdefault(vid, self.ncf_deadline[vid])

    def _nrce_reference(self, vid):
        return min(self.admission_proxy_entry.get(vid, math.inf),
                   self.admission_ncf_deadline.get(vid, math.inf))

    def _nrce_obligated(self, vid):
        return (any(v == vid for _, v in getattr(self, 'reciprocal_pairs', ()))
                or any(vid in yielded for yielded in self.promotions.values())
                or vid in self.promotions)

    def _nrce_can_release(self, vehicle, vehicles, now):
        cfg = self.gap_config
        if (cfg.preconflict_hold_guard
                and vehicle.connection.from_lane in getattr(self.geometry, 'approach_holds', {})):
            return False
        if cfg.nrce_two_regime and vehicle.distance > cfg.nrce_max_release_distance_m:
            return False
        return (vehicle.vehicle_type == 'ICV' and not vehicle.inside
                and vehicle.vehicle_id not in self.certified
                and not self._committed(vehicle)
                and not self._nrce_obligated(vehicle.vehicle_id)
                and self._handback_allowed(vehicle, vehicles, now))

    def _nrce_release_trigger(self, vehicle, plan, blockers, vehicles):
        cfg = self.gap_config
        overdue = plan.entry_time - self._nrce_reference(vehicle.vehicle_id) > cfg.nrce_budget_s
        if not cfg.nrce_two_regime:
            return overdue or (not cfg.nrce_defer_overdue and cfg.nrce_release_uncertified)
        exogenous = any(vehicles[b].vehicle_type != 'ICV' for b in blockers if b in vehicles)
        # Observed composition only, with handed-back ICVs treated as exogenous.
        exogenous = exogenous or getattr(self, '_icv_share', 1.) <= .75
        state = self.state_by_vehicle.get(vehicle.vehicle_id)
        trapped = (vehicle.speed < .5 and vehicle.distance <= 16.
                   and float(getattr(state, 'waiting_time', 0.) or 0.) >= .8)
        return exogenous and (overdue or trapped or
            self.online_time_loss_s.get(vehicle.vehicle_id, 0.) >= cfg.nrce_loss_trigger_s)

    def _elective_release_allowed(self, vehicle, plan, blockers, vehicles, now):
        if not self.gap_config.nrce_two_regime:
            return True
        return (self._nrce_can_release(vehicle, vehicles, now)
                and self._nrce_release_trigger(vehicle, plan, blockers, vehicles))

    def _nrce_deadlines_preserved(self, trial, current, vehicles):
        if not self.gap_config.nrce_two_regime:
            return True
        return all(vehicles[k].vehicle_type != 'ICV'
                   or item[0].entry_time <= current[k][0].entry_time + 1e-8
                   or item[0].entry_time <= self._nrce_reference(k) + self.gap_config.nrce_deadline_budget_s
                   for k, item in trial.items() if k in current and k in vehicles)

    def _handback_allowed(
        self, vehicle: _Vehicle, vehicles: Mapping[str, _Vehicle], now: float
    ) -> bool:
        """Hand-back preconditions (all off by default)."""

        cfg = self.gap_config
        vid = vehicle.vehicle_id
        if cfg.native_hold_handback_guard and vehicle.vehicle_type == "ICV":
            ends = self.geometry.native_hold_crossings.get(vehicle.connection.from_lane, {})
            for other in vehicles.values():
                end = ends.get(other.connection.from_lane)
                if end is not None and other.inside and other.s <= end and other.vehicle_id != vid:
                    self.gap_audit.native_hold_handback_blocked += 1
                    return False
        if cfg.reversible_handback and now - self.readmit_time.get(vid, -math.inf) < cfg.readmit_hysteresis_s:
            return False
        if cfg.handback_latch_distance_m is not None and (
            vid in self.certified
            or (vehicle.speed >= 0.5 and vehicle.distance <= cfg.handback_latch_distance_m)
        ):
            self.gap_audit.handback_latched += 1
            return False
        if (
            cfg.handback_dependency_lock
            and self.geometry is not None
            and (vehicle.speed >= 0.5 or not cfg.handback_dependency_lock_stopped_exempt)
        ):
            for other_id in self.certified:
                other = vehicles.get(other_id)
                if other is None or other_id == vid or other.vehicle_type != "ICV":
                    continue
                if (vehicle.connection.from_lane, other.connection.from_lane) not in self.geometry.conflicts:
                    continue
                if self.geometry.yields(other.connection, vehicle.connection) and not self.geometry.yields(
                    vehicle.connection, other.connection
                ):
                    self.gap_audit.handback_dependency_blocked += 1
                    return False
        return True

    def _waiters(self, vehicles: Mapping[str, _Vehicle]) -> list[_Vehicle]:
        """SUMO-driven vehicles waiting (or about to wait) at a hold point."""

        cfg = self.gap_config
        reach = cfg.yield_chain_hold_distance_m + 5.0
        return [
            v
            for v in vehicles.values()
            if ((cfg.nrce_enabled and cfg.nrce_upstream_cliff_guard
                 and v.vehicle_type in ('ICV', 'NATIVE_ICV') and not v.inside
                 and v.distance <= cfg.control_zone_m)
                or ((v.vehicle_type != "ICV" or cfg.cliff_include_icv_waiters)
                    and v.speed < cfg.yield_chain_maximum_speed_mps
                    and v.s <= v.connection.hold_point + 0.5
                    and v.connection.hold_point - v.s <= reach))
        ]

    def _lane_leaders(self, vehicles: Mapping[str, _Vehicle]) -> dict[str, str]:
        lanes: dict[str, list[_Vehicle]] = {}
        for v in vehicles.values():
            if not v.inside:
                lanes.setdefault(v.lane_id, []).append(v)
        leaders: dict[str, str] = {}
        for queue in lanes.values():
            queue.sort(key=lambda v: v.s)
            for follower, leader in zip(queue, queue[1:]):
                if leader.s - follower.s <= self.gap_config.cliff_follow_distance_m:
                    leaders[follower.vehicle_id] = leader.vehicle_id
        return leaders

    def _foe_times(
        self,
        foe: _Vehicle,
        s_o: float,
        b_o: float,
        merge: bool,
        plans: Mapping[str, _Plan],
        vehicles: Mapping[str, _Vehicle],
        now: float,
        leaders: Mapping[str, str],
    ) -> tuple[float, float]:
        cfg = self.gap_config
        length = cfg.vehicle_length_m
        plan = plans.get(foe.vehicle_id)
        if plan is not None:
            return plan.time_at(s_o - b_o, now, foe), plan.time_at(s_o + b_o + length, now, foe)
        a, vmax = cfg.hdv_max_acceleration_mps2, cfg.maximum_speed_mps
        arrive = now + _travel_time(s_o - b_o - foe.s, foe.speed, a, vmax)
        clear = now + _travel_time(s_o + b_o + length - foe.s, foe.speed, a, vmax)
        if self.occupancy_model is not None and foe.vehicle_type != "ICV" and not foe.inside:
            start, end = self._hdv_interval(foe, s_o, now, vehicles, buffer=b_o)
            learned_start, learned_end, _cs, _ce = self._learned_interval(
                foe, s_o, b_o, merge, now, vehicles, start, end
            )
            arrive, clear = max(arrive, learned_start), max(clear, learned_end)
        leader_id = leaders.get(foe.vehicle_id)
        if leader_id is not None and leader_id in plans and foe.s < 0.0:
            leader = vehicles[leader_id]
            if leader.s < 0.0:
                lead_plan = plans[leader_id]
                follow = (
                    lead_plan.time_at(0.0, now, leader)
                    + cfg.same_lane_headway_s
                    + _travel_time(max(0.0, s_o - b_o), lead_plan.entry_speed, a, vmax)
                )
                shift = max(0.0, follow - arrive)
                arrive, clear = arrive + shift, clear + shift
        return arrive, clear

    def _waiter_departure(
        self,
        waiter: _Vehicle,
        vehicles: Mapping[str, _Vehicle],
        now: float,
        plans: Mapping[str, _Plan],
        leaders: Mapping[str, str],
    ) -> tuple[float, list[str]]:
        """Earliest legal departure of a waiting vehicle given these plans.

        The yield-chain gap scan with SUMO-like minimum gap acceptance; foes
        are planned ICVs (exact plans), and other moving vehicles bounded by
        the occupancy model and by a planned same-lane leader.  Returns the
        departure and the foes whose occupancy pushed it back.
        """

        assert self.geometry is not None
        cfg = self.gap_config
        a, vmax, length = cfg.hdv_max_acceleration_mps2, cfg.maximum_speed_mps, cfg.vehicle_length_m
        hold = max(waiter.s, waiter.connection.hold_point)
        depart = now + (cfg.yield_chain_reaction_s if waiter.speed < 0.5 else 0.0)
        if cfg.nrce_enabled and cfg.nrce_upstream_cliff_guard:
            # An approaching waiter cannot depart the hold point at "now".
            depart = max(depart, self._free_flow_time(waiter, now))
        foes = []
        for other in vehicles.values():
            if other.vehicle_id == waiter.vehicle_id:
                continue
            if not self.geometry.yields(waiter.connection, other.connection):
                continue
            points = self.geometry.conflicts.get((waiter.connection.from_lane, other.connection.from_lane))
            if not points:
                continue
            if other.vehicle_id not in plans and other.speed < 0.5:
                continue
            for s_h, s_o, merge, b_h, b_o in points:
                if other.s - length > s_o + b_o or s_h - b_h < waiter.s:
                    continue
                arrive, clear = self._foe_times(other, s_o, b_o, merge, plans, vehicles, now, leaders)
                foes.append((arrive, clear, s_h, b_h, other.vehicle_id))
        binders: list[str] = []
        for arrive, clear, s_h, b_h, other_id in sorted(foes):
            pass_clear = depart + _travel_time(s_h + b_h + length - hold, waiter.speed, a, vmax)
            if pass_clear + cfg.yield_chain_minimum_gap_s <= arrive:
                continue
            reach = _travel_time(s_h - b_h - hold, waiter.speed, a, vmax)
            pushed = max(depart, clear - reach)
            if pushed > depart + 1.0e-6:
                binders.append(other_id)
            depart = pushed
        return depart, binders

    def _creates_cliff(
        self,
        result: Mapping[str, tuple[_Plan, set[str], bool, bool]],
        reference: Mapping[str, tuple[_Plan, set[str], bool, bool]],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> bool:
        waiters = self._waiters(vehicles)
        if not waiters:
            return False
        leaders = self._lane_leaders(vehicles)
        trial = {k: v[0] for k, v in result.items()}
        base = {k: v[0] for k, v in reference.items()}
        for waiter in waiters:
            after, _ = self._waiter_departure(waiter, vehicles, now, trial, leaders)
            before, _ = self._waiter_departure(waiter, vehicles, now, base, leaders)
            if after - before > self.gap_config.cliff_veto_s:
                return True
        return False

    def _cliff_relief(
        self,
        result: Mapping[str, tuple[_Plan, set[str], bool, bool]],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> set[str]:
        """ICVs whose planned delay alone pushes a waiter over a gap cliff."""

        waiters = self._waiters(vehicles)
        if not waiters:
            return set()
        cfg = self.gap_config
        leaders = self._lane_leaders(vehicles)
        plans = {k: v[0] for k, v in result.items()}
        fixed = {k: p for k, p in plans.items() if k in vehicles and self._committed(vehicles[k])}
        chosen: set[str] = set()
        for waiter in waiters:
            planned, binders = self._waiter_departure(waiter, vehicles, now, plans, leaders)
            native, _ = self._waiter_departure(waiter, vehicles, now, fixed, leaders)
            if planned - native <= cfg.cliff_veto_s:
                continue
            culprits = []
            for other_id in set(binders):
                other = vehicles.get(other_id)
                if (
                    other is None
                    or other_id not in plans
                    or other_id in fixed
                    or other_id in chosen
                    or other_id in self.promotions
                    or (cfg.nrce_enabled and self._nrce_obligated(other_id))
                    or other.inside
                ):
                    continue
                delay = plans[other_id].entry_time - self.native_proxy_entry.get(other_id, math.inf)
                if cfg.nrce_enabled and cfg.nrce_upstream_cliff_guard:
                    # Also test early elective crossings: either direction can
                    # close another vehicle's usable gap. A binding vehicle is
                    # eligible only if removing its plan really restores it.
                    without = {k: p for k, p in plans.items() if k != other_id}
                    relieved, _ = self._waiter_departure(waiter, vehicles, now, without, leaders)
                    if planned - relieved > cfg.cliff_veto_s:
                        culprits.append((planned-relieved, other_id))
                elif delay > 0.5:
                    culprits.append((delay, other_id))
            for _delay, other_id in sorted(culprits, reverse=True):
                if self._handback_allowed(vehicles[other_id], vehicles, now):
                    chosen.add(other_id)
                    break
        return chosen

    def _try_readmission(
        self,
        managed: Sequence[_Vehicle],
        applied_order: list[_Vehicle],
        result: dict[str, tuple[_Plan, set[str], bool, bool]],
        shadow: dict[str, tuple[_Plan, set[str], bool, bool]],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ):
        """Take one handed-back ICV back when the plan clearly beats native."""

        del applied_order
        cfg = self.gap_config
        candidates = sorted(
            (
                v
                for v in vehicles.values()
                if v.vehicle_type == "NATIVE_ICV"
                and v.vehicle_id in self.deferred
                and not v.inside
                and cfg.readmit_min_distance_m <= v.distance <= cfg.control_zone_m
                and now - self.deferred_time.get(v.vehicle_id, -math.inf) >= 1.0
                and now - self.readmit_checked.get(v.vehicle_id, -math.inf) >= cfg.readmit_check_interval_s
            ),
            key=lambda v: v.distance,
        )
        if not candidates:
            return None
        candidate = candidates[0]
        vid = candidate.vehicle_id
        self.readmit_checked[vid] = now
        self.gap_audit.readmission_trials += 1
        modified = dict(vehicles)
        modified[vid] = replace(candidate, vehicle_type="ICV")
        previous_ids = self.managed_ids
        self.managed_ids = previous_ids | {vid}
        expanded = list(managed) + [modified[vid]]
        if cfg.rl_priority_order == 'neutral_regret_v2':
            planner = self._priority_planner_copy()
            base_order, base_result, expanded_shadow = planner._baseline_plans(expanded, modified, now, record=False)
            order = planner._apply_promotions(base_order, expanded_shadow, now)
            trial = base_result if order is base_order else planner._plan_pass(order, modified, now)
        else:
            planner = self
            expanded_shadow = None
            order = self._apply_promotions(self._planning_order(expanded, now), shadow, now)
            trial = self._plan_pass(order, modified, now)
        if cfg.native_proxy_adopted_only:
            proxy = planner._proxy_by_pass.get(id(trial), {}).get(vid, math.inf)
        else:
            proxy = planner.native_proxy_entry.get(vid, math.inf)
        plan = trial[vid][0]
        accept = plan.feasible and plan.entry_time <= proxy - cfg.readmit_min_gain_s
        if cfg.nrce_enabled and cfg.nrce_readmit_free_slot:
            accept = accept or self._nrce_free_slot(trial[vid])
        if accept and expanded_shadow is not None:
            accept = self._regret_bounded(trial, expanded_shadow, modified, now)
        if accept:
            for other_id, item in result.items():
                new = trial.get(other_id)
                if new is None or new[0].entry_time - item[0].entry_time > cfg.courtesy_max_delay_s + 1.0e-6 or (
                    item[0].feasible and not new[0].feasible
                ):
                    accept = False
                    break
        if accept and cfg.cliff_veto_s is not None and self._creates_cliff(trial, result, modified, now):
            self.gap_audit.cliff_vetoes += 1
            accept = False
        if accept and cfg.nrce_enabled and cfg.reciprocal_passby_enabled:
            from src.control.reciprocal_passby import rejection
            # The readmitted vehicle has no managed incumbent plan. Supply its
            # online native-proxy slot, retaining every existing incumbent.
            # No measured native trajectory is consulted.
            native_reference = dict(result)
            native_reference[vid] = (replace(plan, entry_time=proxy), set(), False, False)
            if not math.isfinite(proxy) or rejection(planner, trial, native_reference, expanded_shadow or trial, modified, now,
                         tuple(getattr(self, 'reciprocal_pairs', ()))):
                accept = False
        if accept and self.operators_custom:
            base = self._operator_features(modified[vid], plan, trial[vid][1], modified, now)
            extra = self._operator_extra_features(modified[vid], base, modified, now)
            _defer, readmit, _pet = self.operators.modulate(base, extra, 0.0)
            if not readmit:
                self.gap_audit.operator_readmit_vetoes += 1
                accept = False
        if not accept:
            self.managed_ids = previous_ids
            self.plans = {k: v[0] for k, v in result.items()}
            return None
        self.deferred.discard(vid)
        self.readmit_time[vid] = now
        self.gap_audit.readmissions += 1
        if expanded_shadow is not None:
            self.promotions = planner.promotions
            trial = self._plan_pass(order, modified, now)
            shadow = expanded_shadow
        else:
            shadow = dict(shadow)
            shadow[vid] = trial[vid]
        return order, trial, shadow, modified

    @staticmethod
    def _nrce_free_slot(item):
        """Readmit only a fully certified slot requiring no elective slowing.

        The historical native proxy uses the same windows with smaller gaps,
        so beating that proxy is not needed for this additional opt-in case.
        It is an admissibility check, not a claim of counterfactual gain.
        """
        plan, _blockers, certificate, hard_ok = item
        return bool(plan.feasible and certificate and hard_ok
                    and plan.entry_speed > .1
                    and plan.entry_time <= plan.free_flow_entry_time + .05)

    # ------------------------------------------- ICV-ICV pair negotiation
    def _followers(self, vehicle: _Vehicle, vehicles: Mapping[str, _Vehicle]) -> list[_Vehicle]:
        reach = self.gap_config.cliff_follow_distance_m
        return sorted(
            (
                v
                for v in vehicles.values()
                if v.vehicle_id != vehicle.vehicle_id
                and v.lane_id == vehicle.lane_id
                and not v.inside
                and 0.0 < vehicle.s - v.s <= reach
            ),
            key=lambda v: -v.s,
        )

    def _operator_features(
        self,
        vehicle: _Vehicle,
        plan: _Plan,
        blockers: set[str],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> dict[str, float]:
        """Numeric per-vehicle features handed to the operator slots."""

        raw = self._policy_features(vehicle, plan, blockers, vehicles, now)
        state = self.state_by_vehicle.get(vehicle.vehicle_id)
        followers = self._followers(vehicle, vehicles)
        return {
            "road_major": float(raw.pop("road") == "major"),
            "turn_left": float(raw.get("turn") == "L"),
            "turn_straight": float(raw.get("turn") == "S"),
            "turn_right": float(raw.pop("turn") == "R"),
            **{k: float(v) for k, v in raw.items()},
            "waiting_s": float(getattr(state, "waiting_time", 0.0) or 0.0),
            "entry_speed_mps": float(plan.entry_speed),
            "stop_required": float(plan.entry_speed < 2.0 and not vehicle.inside),
            "followers": float(len(followers)),
            "hdv_followers": float(sum(f.vehicle_type != "ICV" for f in followers)),
            "plan_entry_in_s": float(plan.entry_time - now),
            "free_flow_entry_in_s": float(plan.free_flow_entry_time - now),
        }

    def _operator_extra_features(
        self, vehicle: _Vehicle, base: Mapping[str, float], vehicles: Mapping[str, _Vehicle], now: float
    ) -> dict[str, float]:
        """Slot synthesize_interaction_features (only when a custom one is loaded)."""

        if "synthesize_interaction_features" not in self.operators.custom:
            return {}
        assert self.geometry is not None
        chain = [
            {"is_icv": float(f.vehicle_type == "ICV"), "gap_m": float(vehicle.s - f.s), "speed_mps": float(f.speed)}
            for f in self._followers(vehicle, vehicles)[:5]
        ]
        quantiles = []
        conn = vehicle.connection
        for other in vehicles.values():
            if other.vehicle_type == "ICV" or other.inside or other.vehicle_id == vehicle.vehicle_id:
                continue
            points = self.geometry.conflicts.get((conn.from_lane, other.connection.from_lane))
            if not points:
                continue
            _s_i, s_o, merge, _b_i, b_o = points[0]
            start, end = self._hdv_interval(other, s_o, now, vehicles, buffer=b_o)
            if self.occupancy_model is not None:
                start, end, _cs, _ce = self._learned_interval(other, s_o, b_o, merge, now, vehicles, start, end)
            if start - now > 15.0:
                continue
            quantiles.append(
                {
                    "enter_in_s": float(start - now),
                    "clear_in_s": float(end - now),
                    "speed_mps": float(other.speed),
                    "distance_m": float(other.distance),
                    "has_priority": float(self.geometry.yields(conn, other.connection)),
                }
            )
            if len(quantiles) >= 6:
                break
        return self.operators.features(base, chain, quantiles)

    def _negotiate_pairs(
        self,
        statutory: list[_Vehicle],
        applied_order: list[_Vehicle],
        result: dict[str, tuple[_Plan, set[str], bool, bool]],
        shadow: dict[str, tuple[_Plan, set[str], bool, bool]],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> tuple[list[_Vehicle], dict[str, tuple[_Plan, set[str], bool, bool]]] | None:
        """Try letting a delayed ICV pass ahead of a conflicting ICV.

        Both orders are planned exactly (so every certificate keeps its
        meaning); the swap is adopted when the operator-weighted cost
        w_a*d_a^2 + w_b*d_b^2 (+ bias) falls, the yielding ICV loses at most
        ``negotiation_max_second_delay_s``, every other planned vehicle stays
        within the regret budget, and no waiter is pushed over a gap cliff.
        """

        assert self.geometry is not None
        cfg = self.gap_config
        position = {v.vehicle_id: i for i, v in enumerate(applied_order)}
        pairs = []
        for vehicle in applied_order:
            a = vehicle.vehicle_id
            if a in self.promotions or vehicle.inside or self._committed(vehicle):
                continue
            if cfg.promotion_excludes_internal_wait and vehicle.connection.hold_point > 0.0:
                continue
            plan_a = result[a][0]
            delay_a = plan_a.entry_time - plan_a.free_flow_entry_time
            if delay_a < cfg.negotiation_min_delay_s:
                continue
            for other in applied_order[: position[a]]:
                b = other.vehicle_id
                if (
                    b in self.promotions
                    or other.inside
                    or self._committed(other)
                    or (vehicle.connection.from_lane, other.connection.from_lane) not in self.geometry.conflicts
                    or (cfg.promotion_excludes_internal_wait and other.connection.hold_point > 0.0)
                ):
                    continue
                if abs(result[b][0].entry_time - plan_a.entry_time) > cfg.negotiation_window_s:
                    continue
                pairs.append((delay_a, a, b))
        if not pairs:
            return None
        pairs.sort(reverse=True)
        for _delay, a, b in pairs[: cfg.negotiation_max_pairs]:
            self.gap_audit.negotiation_trials += 1
            trial_order = self._apply_promotions(statutory, shadow, now, extra=(a, frozenset({b})))
            trial = self._plan_pass(trial_order, vehicles, now)
            restore = {k: v[0] for k, v in result.items()}
            plan_a0, plan_b0 = result[a][0], result[b][0]
            plan_a1, plan_b1 = trial[a][0], trial[b][0]
            gain = plan_a0.entry_time - plan_a1.entry_time
            loss_b = plan_b1.entry_time - plan_b0.entry_time
            accept = (
                plan_a1.feasible
                and plan_b1.feasible
                and gain >= cfg.negotiation_min_gain_s
                and loss_b <= cfg.negotiation_max_second_delay_s + 1.0e-6
            )
            if accept:
                for vid, item in result.items():
                    if vid in (a, b):
                        continue
                    new = trial.get(vid)
                    if new is None or new[0].entry_time - item[0].entry_time > cfg.courtesy_max_delay_s + 1.0e-6 or (
                        item[0].feasible and not new[0].feasible
                    ):
                        accept = False
                        break
            if accept and cfg.cliff_veto_s is not None and self._creates_cliff(trial, result, vehicles, now):
                self.gap_audit.cliff_vetoes += 1
                accept = False
            if accept:
                fa = self._operator_features(vehicles[a], plan_a1, trial[a][1], vehicles, now)
                fb = self._operator_features(vehicles[b], plan_b1, trial[b][1], vehicles, now)
                d_a0 = plan_a0.entry_time - plan_a0.free_flow_entry_time
                d_a1 = plan_a1.entry_time - plan_a1.free_flow_entry_time
                d_b0 = plan_b0.entry_time - plan_b0.free_flow_entry_time
                d_b1 = plan_b1.entry_time - plan_b1.free_flow_entry_time
                fa.update(delay_first_s=d_a1, delay_second_s=d_a0,
                          stops_if_second=float(plan_a0.entry_speed < 2.0))
                fb.update(delay_first_s=d_b0, delay_second_s=d_b1,
                          stops_if_second=float(plan_b1.entry_speed < 2.0))
                features = {}
                if "synthesize_interaction_features" in self.operators.custom:
                    features.update({f"a_{k}": v for k, v in self._operator_extra_features(vehicles[a], fa, vehicles, now).items()})
                    features.update({f"b_{k}": v for k, v in self._operator_extra_features(vehicles[b], fb, vehicles, now).items()})
                w_a, w_b, bias = self.operators.priority(fa, fb, features)
                cost_keep = w_a * d_a0 ** 2 + w_b * d_b0 ** 2
                cost_swap = w_a * d_a1 ** 2 + w_b * d_b1 ** 2 + bias
                accept = cost_swap < cost_keep - 1.0e-6
            if not accept:
                self.plans = restore
                continue
            self.promotions[a] = frozenset({b})
            self.promotion_budgets[a] = max(cfg.courtesy_max_delay_s, cfg.negotiation_max_second_delay_s)
            self.gap_audit.negotiation_swaps += 1
            return trial_order, trial
        return None

    def _try_new_promotion(
        self,
        statutory: list[_Vehicle],
        applied_order: list[_Vehicle],
        result: dict[str, tuple[_Plan, set[str], bool, bool]],
        shadow: dict[str, tuple[_Plan, set[str], bool, bool]],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> tuple[list[_Vehicle], dict[str, tuple[_Plan, set[str], bool, bool]]] | None:
        """Promote the most-delayed starving ICV ahead of ICV blockers.

        Accept only if (i) its own entry improves by the minimum benefit and
        (ii) every other vehicle stays within the regret budget relative to
        the statutory shadow plan computed in the same step.
        """

        cfg = self.gap_config
        candidates = []
        for vehicle in applied_order:
            vid = vehicle.vehicle_id
            plan, blockers, _cert, _hard = result[vid]
            if cfg.reciprocal_passby_enabled and (vehicle.vehicle_type != 'ICV' or vid in self.reciprocal_active):
                continue
            if vid in self.promotions or self._committed(vehicle) or vehicle.inside:
                continue
            if cfg.promotion_excludes_internal_wait and vehicle.connection.hold_point > 0.0:
                continue
            delay = plan.entry_time - plan.free_flow_entry_time
            if delay < cfg.courtesy_trigger_delay_s:
                continue
            icv_blockers = frozenset(
                b
                for b in blockers
                if b in self.managed_ids
                and vehicles[b].vehicle_type == "ICV"
                and not self._committed(vehicles[b])
                and b not in self.promotions
                and not (cfg.promotion_excludes_internal_wait and vehicles[b].connection.hold_point > 0.0)
            )
            if not icv_blockers:
                continue
            candidates.append((delay, vid, icv_blockers))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        delay, vid, blocked = candidates[0]
        self.gap_audit.promotion_trials += 1
        # Promote ahead of every uncommitted ICV currently planned before it
        # that it conflicts with, so the promoted window is not re-blocked.
        trial_order = self._apply_promotions(
            statutory, shadow, now, extra=(vid, blocked)
        )
        if cfg.reciprocal_passby_enabled:
            from src.control.reciprocal_passby import constrained_order, rejection
            trial_order = constrained_order(trial_order, self.reciprocal_pairs)
            probe = self._priority_planner_copy()
            probe._reciprocal_targets = dict(self.reciprocal_rush_targets)
            trial = probe._plan_pass(trial_order, vehicles, now)
            if rejection(probe, trial, result, shadow, vehicles, now, tuple(self.reciprocal_pairs)):
                self.reciprocal_stats['courtesy_fallback_rejected'] += 1
                return None
        else:
            trial = self._plan_pass(trial_order, vehicles, now)
        base_entry = result[vid][0].entry_time
        new_entry = trial[vid][0].entry_time
        if new_entry > base_entry - cfg.courtesy_min_benefit_s:
            self.plans = {k: v[0] for k, v in result.items()}
            return None
        previous = dict(self.promotions)
        self.promotions[vid] = blocked
        if not self._regret_bounded(trial, shadow, vehicles, now, protect_all=cfg.reciprocal_passby_enabled):
            self.promotions = previous
            self.plans = {k: v[0] for k, v in result.items()}
            return None
        if cfg.reciprocal_passby_enabled:
            from src.control.reciprocal_passby import adopt
            adopt(self, probe, trial, self.reciprocal_pairs)
        self.gap_audit.courtesy_insertions += 1
        return trial_order, trial

    # ------------------------------------------------ world-model RL policy
    def _rl_act(self, vehicles: Mapping[str, _Vehicle], now: float) -> None:
        """Every rl_interval_s: tokens -> residual actor (+ exploration) -> (p, delta) per ICV."""

        cfg = self.gap_config
        if now - self._rl_updated < cfg.rl_interval_s - 1.0e-6:
            return
        self._rl_updated = now
        from src.wmrl.obs import build_tokens, movement_relations

        if self._rl_relations is None:
            self._rl_relations = movement_relations(self.geometry)
        conflict, _yields = self._rl_relations
        x, mask, ids, mv = build_tokens(self, vehicles, now)
        valid = mv >= 0
        conflict_tokens = np.zeros((len(mv), len(mv)), np.float32)
        conflict_tokens[np.ix_(valid, valid)] = conflict[np.ix_(mv[valid], mv[valid])]
        cond = np.zeros((len(mv), 2), np.float32)
        controllable = np.array([k < len(ids) and vehicles[ids[k]].vehicle_type == "ICV"
                                 and ids[k] in self.managed_ids for k in range(len(mv))])
        if cfg.rl_delay_reference == 'admission_v3':
            for k, vid in enumerate(ids):
                if controllable[k]:
                    v = vehicles[vid]
                    reference = self._free_flow_time(v, now)
                    self.rl_entry_reference.setdefault(vid,reference)
            self.rl_entry_reference = {v:t for v,t in self.rl_entry_reference.items() if v in vehicles}
        vid_idx=np.full(len(mv),-1,np.int32);lane_idx=vid_idx.copy()
        for k,vid in enumerate(ids):
            vid_idx[k]=self._rl_entity_ids.setdefault(vid,len(self._rl_entity_ids))
            lane=vehicles[vid].connection.from_lane
            lane_idx[k]=self._rl_lane_ids.setdefault(lane,len(self._rl_lane_ids))
        # Replay retains its encounter-order registry. Versioned physical-lane
        # policies receive canonical map indices through a separate view.
        exact=self.rl_policy.meta.get('lane_identity_schema')=='canonical_physical_v1'
        model_lane=lane_idx
        if exact:
            from src.wmrl.arrivals import physical_lanes
            names=physical_lanes();model_lane=np.full_like(lane_idx,-1)
            for k,vid in enumerate(ids):model_lane[k]=names.index(vehicles[vid].connection.from_lane)
        if self.rl_policy.bilateral:
            from src.wmrl.graph import conditioning
            cond=conditioning(x,mask.astype(np.float32),controllable.astype(np.float32),np,
                              self.rl_policy.meta.get('modulator_weights'),model_lane,lane_geometry=exact)
        mean = self.rl_policy.mean(x,mask,conflict_tokens,cond,controllable=controllable,
                                   vid=vid_idx,lane=model_lane)
        act = mean.copy()
        if cfg.rl_explore_std > 0.0 or cfg.rl_explore_gate > 0.0:
            for k, vid in enumerate(ids):
                if not controllable[k]:
                    continue
                if vid not in self.rl_noise or self.rl_rng.random() < cfg.rl_explore_resample:
                    draw = np.zeros(3, np.float32)
                    draw[:2] = self.rl_rng.standard_normal(2).astype(np.float32) * cfg.rl_explore_std
                    if self.rl_rng.random() >= cfg.rl_explore_fraction:
                        draw[:] = 0.0
                    if self.rl_rng.random() < cfg.rl_explore_gate:
                        draw[2] = 2.0 if self.rl_rng.random() < 0.5 else -2.0
                    self.rl_noise[vid] = draw
                act[k] = act[k] + self.rl_noise[vid]
        act = self.rl_policy.executed(act)
        act[~controllable] = 0.0
        p, d, g = self.rl_policy.to_actions(act)
        self.rl_priority = {vid: float(p[k]) for k, vid in enumerate(ids) if controllable[k] and p[k] != 0.0}
        self.rl_delay = {vid: float(d[k]) for k, vid in enumerate(ids) if controllable[k] and d[k] != 0.0}
        self.rl_gate = {vid: float(g[k]) for k, vid in enumerate(ids) if controllable[k] and abs(g[k]) > 0.5}
        for vid, (op, od, og) in self.rl_override.items():
            if vid in ids and controllable[ids.index(vid)]:
                actual=self.rl_policy.from_actions(op,od,og)
                self.rl_priority[vid],self.rl_delay[vid],self.rl_gate[vid]=op,od,float(actual[2])
                act[ids.index(vid)]=actual
        self.rl_policy.record_action(act)
        self.rl_noise = {vid: n for vid, n in self.rl_noise.items() if vid in vehicles}
        if cfg.rl_transition_log:
            self.rl_log.append((round(now, 1), x.astype(np.float16), mask, list(ids), mv,
                                act.astype(np.float16), mean.astype(np.float16), controllable, lane_idx))

    # -------------------------------------------- native counterfactual (NCF)
    def _ncf_update(self, vehicles: Mapping[str, _Vehicle], now: float) -> None:
        """Record boundary crossings; refresh deadlines of planned ICVs."""

        cfg = self.gap_config
        ctx = self.ncf_ctx
        for vid, state in sorted(self.state_by_vehicle.items()):
            if vid in ctx.rec or state.inside_target_junction or state.distance_to_stop_line is None:
                continue
            d = float(state.distance_to_stop_line)
            if 0.0 <= d <= cfg.ncf_boundary_m:
                lane = str(state.lane_id)
                try:
                    idx = int(lane.rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    idx = 0
                ctx.add(vid, (float(state.simulation_time), str(state.movement_id), str(state.vehicle_type) == "ICV",
                              float(state.speed), idx, str(state.approach) + str(idx)))
                self.gap_audit.ncf_records += 1
        if now - self._ncf_updated < cfg.ncf_update_interval_s - 1.0e-6:
            return
        self._ncf_updated = now
        ids = [vid for vid, v in vehicles.items() if v.vehicle_type == "ICV" and not v.inside and vid in ctx.rec]
        self.ncf_deadline = {vid: t for vid, t in self.ncf_deadline.items() if vid in vehicles}
        if not ids:
            return
        x = np.stack([ctx.features(vid, now) for vid in ids])
        bound = self.ncf_model.deadline_bound(x, cfg.ncf_quantile)
        for vid, b in zip(ids, bound):
            self.ncf_deadline[vid] = ctx.rec[vid][0] + float(b) + cfg.ncf_delta_s
            self.ncf_trace.append((round(now, 1), vid, round(self.ncf_deadline[vid], 2)))

    def _ncf_overdue(self, result: Mapping[str, tuple[_Plan, set[str], bool, bool]]) -> dict[str, float]:
        return {vid: item[0].entry_time - self.ncf_deadline[vid]
                for vid, item in result.items() if vid in self.ncf_deadline}

    def _try_ncf_promotion(
        self,
        statutory: list[_Vehicle],
        applied_order: list[_Vehicle],
        result: dict[str, tuple[_Plan, set[str], bool, bool]],
        shadow: dict[str, tuple[_Plan, set[str], bool, bool]],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> tuple[list[_Vehicle], dict[str, tuple[_Plan, set[str], bool, bool]]] | None:
        """Promote the most overdue ICV (plan later than its NCF deadline)."""

        cfg = self.gap_config
        overdue = self._ncf_overdue(result)
        if cfg.nrce_two_regime:
            overdue = {k: item[0].entry_time - self._nrce_reference(k) - cfg.nrce_promotion_trigger_s
                       for k, item in result.items()}
        candidates = []
        for vehicle in applied_order:
            vid = vehicle.vehicle_id
            late = overdue.get(vid, -math.inf)
            if late <= 0.0:
                continue
            self.gap_audit.ncf_at_risk_steps += 1
            if vid in self.promotions or self._committed(vehicle) or vehicle.inside:
                continue
            if cfg.promotion_excludes_internal_wait and vehicle.connection.hold_point > 0.0:
                continue
            blockers = result[vid][1]
            if cfg.nrce_two_regime and any(vehicles[b].vehicle_type != 'ICV' for b in blockers if b in vehicles):
                continue
            icv_blockers = frozenset(
                b
                for b in blockers
                if b in self.managed_ids
                and vehicles[b].vehicle_type == "ICV"
                and not self._committed(vehicles[b])
                and b not in self.promotions
                and not (cfg.promotion_excludes_internal_wait and vehicles[b].connection.hold_point > 0.0)
            )
            if icv_blockers:
                candidates.append((late, vid, icv_blockers))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        for _late, vid, blocked in candidates[: max(1, cfg.ncf_max_trials)]:
            self.gap_audit.ncf_trials += 1
            trial_order = self._apply_promotions(statutory, shadow, now, extra=(vid, blocked))
            trial = self._plan_pass(trial_order, vehicles, now)
            if trial[vid][0].entry_time > result[vid][0].entry_time - cfg.ncf_min_benefit_s:
                self.gap_audit.ncf_no_benefit += 1
                self.plans = {k: v[0] for k, v in result.items()}
                continue
            previous = dict(self.promotions)
            self.promotions[vid] = blocked
            if not self._regret_bounded(trial, shadow, vehicles, now):
                self.gap_audit.ncf_regret_rejects += 1
                self.promotions = previous
                self.plans = {k: v[0] for k, v in result.items()}
                continue
            if (not self._nrce_deadlines_preserved(trial, result, vehicles)
                    or (cfg.nrce_two_regime and cfg.cliff_veto_s is not None
                        and self._creates_cliff(trial, result, vehicles, now))):
                self.gap_audit.ncf_pareto_vetoes += 1
                self.promotions = previous
                self.plans = {k: v[0] for k, v in result.items()}
                continue
            after = self._ncf_overdue(trial)
            if any(after.get(w, -math.inf) > 0.0 >= late_w for w, late_w in overdue.items() if w != vid):
                self.gap_audit.ncf_pareto_vetoes += 1
                self.promotions = previous
                self.plans = {k: v[0] for k, v in result.items()}
                continue
            self.gap_audit.ncf_promotions += 1
            self.gap_audit.ncf_benefit_sum_s += result[vid][0].entry_time - trial[vid][0].entry_time
            return trial_order, trial
        return None

    def _arbitrate(
        self,
        statutory: list[_Vehicle],
        applied_order: list[_Vehicle],
        result: dict[str, tuple[_Plan, set[str], bool, bool]],
        shadow: dict[str, tuple[_Plan, set[str], bool, bool]],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> tuple[list[_Vehicle], dict[str, tuple[_Plan, set[str], bool, bool]]] | None:
        """Apply a due arbitration decision, then raise a new one if idle.

        The arbiter only picks from counterfactual promotions computed here;
        a choice is re-validated against the current shadow plan with the
        same regret check as courtesy promotions before it takes effect.
        """

        arbiter = self.arbiter_hook
        adopted = None
        due = arbiter.poll(now)
        if due is not None:
            vid, option, record = due
            record["outcome"] = "kept"
            if option is not None:
                record["outcome"] = "rejected_at_apply"
                vehicle = vehicles.get(vid)
                blocked = frozenset(
                    b
                    for b in option["blocked"]
                    if b in self.managed_ids and not self._committed(vehicles[b])
                )
                record["precondition"] = (
                    "vehicle_left" if vehicle is None or vid not in self.managed_ids
                    else "already_promoted" if vid in self.promotions
                    else "vehicle_committed" if self._committed(vehicle) or vehicle.inside
                    else "blockers_committed" if not blocked
                    else "ok"
                )
                if record["precondition"] == "ok":
                    trial_order = self._apply_promotions(
                        statutory, shadow, now, extra=(vid, blocked)
                    )
                    trial = self._plan_pass(trial_order, vehicles, now)
                    gain = result[vid][0].entry_time - trial[vid][0].entry_time
                    previous = (dict(self.promotions), dict(self.promotion_budgets))
                    self.promotions[vid] = blocked
                    self.promotion_budgets[vid] = arbiter.budget_for(option)
                    record["gain_at_apply_s"] = round(gain, 3)
                    record["max_regret_at_apply_s"] = round(
                        max(
                            (
                                p[0].entry_time - shadow[k][0].entry_time
                                for k, p in trial.items()
                                if k in shadow and k not in self.promotions
                            ),
                            default=0.0,
                        ),
                        3,
                    )
                    if gain >= arbiter.min_benefit_s and self._regret_bounded(trial, shadow, vehicles, now):
                        record["outcome"] = "applied"
                        self.gap_audit.arbiter_promotions += 1
                        adopted = (trial_order, trial)
                        applied_order, result = adopted
                    else:
                        self.promotions, self.promotion_budgets = previous
                        self.plans = {k: v[0] for k, v in result.items()}
        if arbiter.busy():
            return adopted

        candidates = []
        for vehicle in applied_order:
            vid = vehicle.vehicle_id
            plan, blockers, _cert, _hard = result[vid]
            if (
                vid in self.promotions
                or self._committed(vehicle)
                or vehicle.inside
                or not arbiter.eligible(vid, now)
            ):
                continue
            delay = plan.entry_time - plan.free_flow_entry_time
            if delay < arbiter.trigger_delay_s:
                continue
            # Only blockers that can still yield when the answer lands.
            icv_blockers = [
                b
                for b in blockers
                if b in self.managed_ids
                and vehicles[b].vehicle_type == "ICV"
                and not _physically_committed(
                    vehicles[b], self.gap_config, reaction_s=0.2 + arbiter.latency_s
                )
                and b not in self.promotions
            ]
            if icv_blockers:
                candidates.append((delay, vid, icv_blockers))
        if not candidates:
            return adopted
        delay, vid, blockers = max(candidates)
        blockers.sort(key=lambda b: result[b][0].entry_time)
        # Option j = insert the stuck vehicle after the first j blockers (in
        # planned entry order) and ahead of the rest; j = 0 is the full
        # promotion that the courtesy rule tries.
        positions = sorted(
            {
                round(i * (len(blockers) - 1) / max(1, arbiter.max_blocker_subsets - 1))
                for i in range(arbiter.max_blocker_subsets)
            }
        )
        subsets = [blockers[j:] for j in positions]

        def label(v: _Vehicle) -> str:
            road = "major" if v.connection.movement[:1] in {"E", "W"} else "minor"
            return f"{v.vehicle_type} {v.connection.movement} ({road} road)"

        by_lane: dict[str, list[_Vehicle]] = {}
        for v in vehicles.values():
            if not v.inside:
                by_lane.setdefault(v.connection.from_lane, []).append(v)

        def hdv_followers(v: _Vehicle) -> int:
            """HDVs car-following directly behind ``v`` (delayed with it)."""
            behind = sorted(
                (u for u in by_lane.get(v.connection.from_lane, ()) if u.s < v.s),
                key=lambda u: -u.s,
            )
            count, front = 0, v
            for u in behind:
                if u.vehicle_type == "ICV" or front.s - u.s > max(20.0, 2.0 * u.speed + 7.0):
                    break
                count, front = count + 1, u
            return count

        options = []
        screened = []
        seen: set[tuple] = set()
        for subset in subsets:
            trial_order = self._apply_promotions(
                statutory, shadow, now, extra=(vid, frozenset(subset))
            )
            trial = self._plan_pass(trial_order, vehicles, now)
            gain = result[vid][0].entry_time - trial[vid][0].entry_time
            delayed = []
            admissible = gain >= arbiter.min_benefit_s
            for other, (plan, _b, _c, _h) in trial.items():
                base = shadow.get(other)
                if other == vid or base is None or other in self.promotions:
                    continue
                extra = plan.entry_time - base[0].entry_time
                if base[0].feasible and not plan.feasible:
                    admissible = False
                if extra > 0.05:
                    delayed.append((extra, vehicles[other]))
            if delayed and max(d for d, _v in delayed) > arbiter.request_regret_cap_s:
                admissible = False
            screened.append(
                {
                    "blockers": len(subset),
                    "gain_s": round(gain, 2),
                    "max_delay_s": round(max((d for d, _v in delayed), default=0.0), 2),
                    "admissible": admissible,
                }
            )
            signature = (round(gain, 1), tuple(sorted((v.vehicle_id, round(d, 1)) for d, v in delayed)))
            if admissible and signature not in seen:
                seen.add(signature)
                delayed.sort(key=lambda item: -item[0])
                options.append(
                    {
                        "id": chr(ord("A") + len(options)),
                        "blocked": list(subset),
                        "gain_s": round(gain, 2),
                        "delayed": [
                            {
                                "vehicle": label(v),
                                "delay_s": round(d, 2),
                                "hdv_followers": hdv_followers(v),
                            }
                            for d, v in delayed
                        ],
                        "max_delay_s": round(max((d for d, _v in delayed), default=0.0), 2),
                        "total_delay_s": round(sum(d for d, _v in delayed), 2),
                        # Uncontrolled HDVs queued behind a delayed vehicle
                        # are delayed with it (not visible to the planner).
                        "hdv_follower_delay_s": round(
                            sum(d * hdv_followers(v) for d, v in delayed), 2
                        ),
                    }
                )
        self.plans = {k: v[0] for k, v in result.items()}
        if not options:
            arbiter.no_option(vid, now, screened)
            return adopted
        vehicle = vehicles[vid]
        nearby = [
            v for v in vehicles.values()
            if v.inside or v.distance <= self.gap_config.control_zone_m
        ]
        stuck = {
            "vehicle": label(vehicle),
            "planned_delay_vs_free_flow_s": round(delay, 1),
            "speed_mps": round(vehicle.speed, 1),
            "distance_to_stop_line_m": round(vehicle.distance, 1),
            "vehicles_near_junction": {
                "ICV": sum(1 for v in nearby if v.vehicle_type == "ICV"),
                "HDV": sum(1 for v in nearby if v.vehicle_type != "ICV"),
            },
        }
        arbiter.submit(now=now, vehicle_id=vid, stuck=stuck, options=options)
        return adopted

    def _ungranted_icv_sumo_native_enabled(self) -> bool:
        # Without a certificate the ICV keeps SUMO's full junction arbitration,
        # so a SUMO-admitted entry is legal native service, not a violation.
        return True

    # -------------------------------------------------------------- internals
    def _vehicles(self, libsumo: Any) -> dict[str, _Vehicle]:
        assert self.geometry is not None
        cfg = self.gap_config
        result: dict[str, _Vehicle] = {}
        for state in self.state_by_vehicle.values():
            conn = (self.geometry.topology_connection_for(state)
                    if cfg.connection_mapping == 'topology_v1' else self.geometry.connection_for(state))
            if conn is None:
                continue
            lane = str(state.lane_id)
            if lane in self.geometry.by_internal:
                conn = self.geometry.by_internal[lane]
                s = conn.offsets[conn.internal.index(lane)] + float(state.lane_position)
                inside = True
                distance = 0.0
            elif state.edge_id == conn.outgoing_edge:
                s = conn.path_length + float(state.lane_position)
                if s - cfg.vehicle_length_m > conn.path_length + cfg.conflict_buffer_m:
                    continue
                inside = True
                distance = 0.0
            else:
                if state.distance_to_stop_line is None:
                    continue
                distance = float(state.distance_to_stop_line)
                if distance > cfg.prediction_zone_m:
                    continue
                s = -distance
                inside = False
            vehicle_type = str(state.vehicle_type)
            if vehicle_type == "ICV" and state.vehicle_id in self.deferred:
                vehicle_type = "NATIVE_ICV"  # served by SUMO, predicted like an HDV
            result[state.vehicle_id] = _Vehicle(
                vehicle_id=state.vehicle_id,
                vehicle_type=vehicle_type,
                connection=conn,
                s=s,
                speed=float(state.speed),
                acceleration=float(state.acceleration),
                inside=inside,
                distance=distance,
                lane_id=lane,
                speed_factor=self._speed_factor(libsumo, state.vehicle_id),
                approach_hold=(self.geometry.approach_holds.get(conn.from_lane)
                               if cfg.preconflict_hold_guard and (inside or distance <= cfg.control_zone_m)
                               else None),
            )
        return result

    def _policy_static_features(self, vehicle: _Vehicle) -> dict[str, Any]:
        movement = str(vehicle.connection.movement)
        return {
            "road": "major" if movement[:1] in ("E", "W") else "minor",
            "turn": movement[-1:],
            "icv_share": self._icv_share,
        }

    def _policy_features(
        self,
        vehicle: _Vehicle,
        plan: _Plan,
        blockers: set[str],
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> dict[str, Any]:
        assert self.geometry is not None
        features = self._policy_static_features(vehicle)
        conn = vehicle.connection
        queue, waiters, longest = 0, 0, 0.0
        for other in vehicles.values():
            if other.vehicle_id == vehicle.vehicle_id:
                continue
            if other.connection.from_lane == conn.from_lane:
                if other.s > vehicle.s and other.speed < 0.5 and not other.inside:
                    queue += 1
                continue
            if (
                not other.inside
                and other.speed < 0.5
                and other.distance <= 3.0
                and self.geometry.yields(other.connection, conn)
                and self.geometry.conflicts.get((conn.from_lane, other.connection.from_lane))
            ):
                waiters += 1
                state = self.state_by_vehicle.get(other.vehicle_id)
                longest = max(longest, float(getattr(state, "waiting_time", 0.0) or 0.0))
        known = [vehicles[b] for b in blockers if b in vehicles]
        proxy = self.native_proxy_entry.get(vehicle.vehicle_id, math.inf)
        features.update(
            distance_m=vehicle.distance,
            speed_mps=vehicle.speed,
            plan_delay_s=max(0.0, plan.entry_time - plan.free_flow_entry_time),
            proxy_delta_s=float(np.clip(plan.entry_time - proxy, -45.0, 45.0)),
            lane_queue=float(queue),
            conflict_waiters=float(waiters),
            conflict_max_wait_s=longest,
            binding_hdv=float(sum(v.vehicle_type != "ICV" for v in known)),
            binding_icv=float(sum(v.vehicle_type == "ICV" for v in known)),
        )
        return features

    def _speed_factor(self, libsumo: Any, vehicle_id: str) -> float:
        cached = self.speed_factors.get(vehicle_id)
        if cached is None:
            try:
                cached = float(libsumo.vehicle.getSpeedFactor(vehicle_id))
            except Exception:
                cached = 1.0
            self.speed_factors[vehicle_id] = cached
        return cached

    def _inside_limit(self, vehicle: _Vehicle) -> float:
        return min(
            self.gap_config.maximum_speed_mps,
            vehicle.connection.speed_limit * vehicle.speed_factor,
        )

    def _committed(self, vehicle: _Vehicle) -> bool:
        return _physically_committed(vehicle, self.gap_config)

    def _free_flow_time(self, vehicle: _Vehicle, now: float) -> float:
        cfg = self.gap_config
        return now + _approach_free_time(
            vehicle.planning_hold - vehicle.s,
            vehicle.speed,
            cfg.icv_plan_acceleration_mps2,
            cfg.plan_deceleration_mps2,
            cfg.maximum_speed_mps,
            self._inside_limit(vehicle),
        )

    def _planning_order(self, managed: Sequence[_Vehicle], now: float) -> list[_Vehicle]:
        """Committed vehicles first, then statutory priority, then FCFS."""

        assert self.geometry is not None
        geometry = self.geometry
        rank: dict[str, int] = {}
        # Statutory depth: number of distinct higher-priority links that this
        # link yields to among all links (static, longest-path layering).
        links = list(geometry.connections.values())

        def depth(conn: _Connection, seen: frozenset[str] = frozenset()) -> int:
            if conn.from_lane in rank:
                return rank[conn.from_lane]
            higher = [
                other
                for other in links
                if other.from_lane not in seen
                and other.from_lane != conn.from_lane
                and geometry.yields(conn, other)
                and not geometry.yields(other, conn)
            ]
            value = 0 if not higher else 1 + max(
                depth(other, seen | {conn.from_lane}) for other in higher
            )
            rank[conn.from_lane] = value
            return value

        for conn in links:
            depth(conn)
        self.statutory_rank = rank
        if self.gap_config.rl_priority_order in ('arrival_bounded_v1', 'neutral_regret_v2'):
            return self._arrival_bounded_order(managed, now, rank)
        if self.gap_config.icv_dynamic_row_enabled:
            self._dynamic_statutory_order = sorted(managed, key=lambda v: (
                not self._committed(v), rank.get(v.connection.from_lane, 0),
                self._free_flow_time(v, now), v.vehicle_id))
            return self._dynamic_icv_order(managed, now, rank)
        scale = self.gap_config.rl_priority_scale
        ordered = sorted(
            managed,
            key=lambda v: (
                0 if self._committed(v) else 1,
                rank.get(v.connection.from_lane, 0) - scale * self.rl_priority.get(v.vehicle_id, 0.0),
                self._free_flow_time(v, now),
                v.vehicle_id,
            ),
        )
        if not self.gap_config.rl_bilateral_enabled or not any(
                self.rl_priority.get(v.vehicle_id,0) for v in managed if not self._committed(v)):
            return ordered
        committed=[v for v in ordered if self._committed(v)]
        pending=[v for v in ordered if not self._committed(v)]
        result=list(committed)
        # Choose only frontmost vehicles on each physical entry lane. Learned
        # ICV order never makes an approaching follower pass its lane leader.
        while pending:
            heads=[v for v in pending if not any(w.connection.from_lane==v.connection.from_lane
                   and w.s>v.s for w in pending)]
            chosen=min(heads,key=lambda v:(-self.rl_priority.get(v.vehicle_id,0),
                rank.get(v.connection.from_lane,0),self._free_flow_time(v,now),v.vehicle_id))
            result.append(chosen);pending.remove(chosen)
        return result

    def _dynamic_icv_order(self, managed, now, rank):
        """Persistent pair precedence with hard physical lane/commitment ordering."""
        from itertools import combinations
        from src.control.reciprocal_passby import constrained_order
        cfg = self.gap_config
        live = {v.vehicle_id: v for v in managed}
        self._dynamic_pair_lock = {k: e for k, e in self._dynamic_pair_lock.items()
                                   if all(vid in live for vid in k)}
        eta = {v.vehicle_id: self._free_flow_time(v, now) for v in managed}
        base = sorted(managed, key=lambda v: (not self._committed(v),
                      eta[v.vehicle_id], rank.get(v.connection.from_lane, 0), v.vehicle_id))
        burst_edges = []
        if cfg.icv_compatible_burst_enabled:
            from src.control.compatible_platoon import promote
            base, burst_edges = promote(self, base, now)
        hard, soft = [], []
        for a, b in combinations(base, 2):
            aid, bid = a.vehicle_id, b.vehicle_id
            if a.connection.from_lane == b.connection.from_lane:
                hard.append((aid, bid) if a.s >= b.s else (bid, aid))
                continue
            if self._committed(a) != self._committed(b):
                hard.append((aid, bid) if self._committed(a) else (bid, aid))
                continue
            points = self.geometry.conflicts.get((a.connection.from_lane, b.connection.from_lane), ())
            if not points or self._committed(a) or self._committed(b):
                continue
            key = tuple(sorted((aid, bid)))
            edge = self._dynamic_pair_lock.get(key)
            if edge is None:
                if abs(eta[aid] - eta[bid]) <= cfg.icv_dynamic_hysteresis_s:
                    pair = sorted((a, b), key=lambda v: (rank.get(v.connection.from_lane, 0),
                                  eta[v.vehicle_id], v.vehicle_id))
                    edge = (pair[0].vehicle_id, pair[1].vehicle_id)
                else:
                    edge = (aid, bid) if eta[aid] < eta[bid] else (bid, aid)
            u, v = edge
            if (min(a.distance, b.distance) > cfg.icv_dynamic_reorder_distance_m
                    and eta[v] < eta[u] - cfg.icv_dynamic_reorder_advantage_s):
                edge = (v, u)
            self._dynamic_pair_lock[key] = edge
            soft.append(edge)
        # Add locks only when acyclic. Lane leaders and commitments take precedence.
        from src.control.precedence_graph import accepted_edges
        return constrained_order(base, accepted_edges(base, hard, burst_edges + soft))

    def _arrival_bounded_order(self, managed, now, rank, *, neutral_only=False):
        """Allow an ICV to advance past another only within its relative timing budget."""
        eta = {v.vehicle_id: self._free_flow_time(v, now) for v in managed}
        neutral = sorted(managed, key=lambda v: (
            not self._committed(v), rank.get(v.connection.from_lane, 0), eta[v.vehicle_id], v.vehicle_id))
        if neutral_only:
            return neutral
        priority = {v.vehicle_id: min(1., max(-1., self.rl_priority.get(v.vehicle_id, 0.))) for v in managed}
        half_window = self.gap_config.rl_rush_max_s / 2
        result = []
        for index, vehicle in enumerate(neutral):
            slot = len(result)
            lane = vehicle.connection.from_lane
            # Retain the neutral order within a lane, including any leader
            # that the free-flow estimate placed later than its follower.
            leader_ahead = any(w.connection.from_lane == lane and w.s > vehicle.s for w in neutral[index + 1:])
            if vehicle.vehicle_type == 'ICV' and not self._committed(vehicle) and not leader_ahead:
                while slot:
                    other = result[slot - 1]
                    if other.vehicle_type != 'ICV' or self._committed(other) or other.connection.from_lane == lane:
                        break
                    window = half_window * (priority[vehicle.vehicle_id] - priority[other.vehicle_id])
                    if abs(eta[vehicle.vehicle_id] - eta[other.vehicle_id]) >= window:
                        break
                    slot -= 1
            result.insert(slot, vehicle)
        return result

    def _hdv_interval(
        self,
        other: _Vehicle,
        s_point: float,
        now: float,
        vehicles: Mapping[str, _Vehicle] | None = None,
        buffer: float | None = None,
    ) -> tuple[float, float]:
        cfg = self.gap_config
        buffer = cfg.conflict_buffer_m if buffer is None else buffer
        enter = s_point - buffer - other.s
        leave = s_point + buffer + cfg.vehicle_length_m - other.s
        vmax = self._inside_limit(other) if other.s >= 0 else cfg.maximum_speed_mps
        earliest = now + _travel_time(enter, other.speed, cfg.hdv_max_acceleration_mps2, cfg.maximum_speed_mps)
        start = 0.0 if other.speed > 0.5 else cfg.stopped_start_delay_s
        if (
            cfg.yield_chain_enabled
            and vehicles is not None
            and other.vehicle_type != "ICV"
            and other.speed < cfg.yield_chain_maximum_speed_mps
            and other.connection.hold_point - other.s <= cfg.yield_chain_hold_distance_m
            and s_point > other.s
        ):
            depart = self._yield_chain_departure(other, vehicles, now)
            if depart > now:
                earliest = max(
                    earliest,
                    depart
                    + _travel_time(
                        s_point - buffer - max(other.s, other.connection.hold_point),
                        other.speed,
                        cfg.hdv_max_acceleration_mps2,
                        cfg.maximum_speed_mps,
                    ),
                )
                start = max(start, depart - now)
        clear = now + start + _travel_time(
            leave, max(other.speed, 0.0), cfg.hdv_nominal_acceleration_mps2, vmax
        )
        # Prediction uncertainty grows with horizon (driver imperfection).
        clear += cfg.hdv_uncertainty_growth * max(0.0, clear - now)
        if other.vehicle_type != "ICV" and (
            other.inside or s_point <= other.connection.hold_point + buffer + cfg.vehicle_length_m
        ):
            earliest = now + _travel_time(enter, other.speed, cfg.hdv_max_acceleration_mps2, cfg.maximum_speed_mps)
        if other.inside and self._hdv_hold_dwell(other, s_point, buffer):
            clear = math.inf  # waiting position is inside the swept zone
        return earliest, clear

    def _predicted_intrusion(
        self, hdv: _Vehicle, icv: _Vehicle, points: Sequence[tuple], now: float
    ) -> bool:
        key = (hdv.vehicle_id, icv.vehicle_id)
        if key in self.predicted_intrusions:
            return True
        if hdv.inside or not 0.0 <= hdv.connection.hold_point - hdv.s <= APPROACH_LIMIT_M:
            return False
        assert self.geometry is not None
        if not self.geometry.yields(hdv.connection, icv.connection):
            return False
        plan = self.last_plans.get(icv.vehicle_id)
        if plan is None:
            return False
        # points are (s_icv, s_hdv, merge, b_icv, b_hdv) for this ICV.
        point = next(
            (pt for pt in points if pt[1] - pt[4] >= hdv.s and icv.s <= pt[0] - pt[3]), None
        )
        if point is None:
            return False
        s_i, s_h, merge, b_i, b_h = point
        features = pair_features(self, hdv, icv, plan, (s_h, s_i, merge, b_h, b_i), now)
        p = float(self.yield_model.probability(features)[0])
        if p >= self.gap_config.yield_intrusion_threshold:
            self.predicted_intrusions.add(key)
            self.gap_audit.predicted_intrusions += 1
            return True
        return False

    def _log_yield_pairs(self, vehicles: Mapping[str, _Vehicle], now: float) -> None:
        for v in vehicles.values():
            if v.vehicle_type == "ICV":
                self.icv_track_rows.append((round(now, 1), v.vehicle_id, round(v.s, 2), round(v.speed, 2)))
        if int(round(now * 5)) % 5 != 0:
            return
        rows = yield_pair_rows(self, vehicles, now)
        self.yield_pair_rows.extend(rows)

    def _learned_interval(
        self,
        other: _Vehicle,
        s_point: float,
        buffer: float,
        merge: bool,
        now: float,
        vehicles: Mapping[str, _Vehicle],
        start: float,
        end: float,
    ) -> tuple[float, float, float, float]:
        """Return (planning start, planning end, certificate start, end)."""

        key = (other.vehicle_id, round(s_point, 2), round(start, 2), round(end, 2))
        cached = self.occupancy_cache.get(key)
        if cached is not None:
            return cached
        cfg = self.gap_config
        model = self.occupancy_model
        features = hdv_context_features(self, other, s_point, buffer, merge, now, vehicles, start, end)
        if not model.in_support(features):
            self.gap_audit.learned_out_of_support += 1
            self.occupancy_cache[key] = (start, end, start, end)
            return start, end, start, end
        enter = now + model.bound(features, "enter", cfg.occupancy_enter_quantile)
        # Physical floor: maximum acceleration from the current state, without
        # the start-delay / yield-chain heuristics of the analytical interval.
        physical = now + _travel_time(
            s_point - buffer - other.s, other.speed, cfg.hdv_max_acceleration_mps2, cfg.maximum_speed_mps
        )
        learned = max(physical, enter)
        cert_start = min(learned, start + cfg.occupancy_max_raise_s)
        if other.vehicle_type != "ICV" and (
            other.inside or s_point <= other.connection.hold_point + buffer + cfg.vehicle_length_m
        ):
            # A prediction of yielding cannot postpone physical arrival at a
            # waiting-bay nose, nor erase an already internal vehicle.
            cert_start = min(cert_start, start, physical)
        plan_raise = (
            cfg.occupancy_max_raise_s
            if cfg.occupancy_plan_max_raise_s is None
            else cfg.occupancy_plan_max_raise_s
        )
        learned_start = min(learned, start + plan_raise)
        learned_end = end
        if cfg.occupancy_clear_quantile is not None:
            learned_end = max(end, now + model.bound(features, "clear", cfg.occupancy_clear_quantile))
        cert_end = max(learned_end, cert_start)
        plan_end = cert_end
        if cfg.occupancy_plan_clear_quantile is not None:
            plan_end = now + model.bound(features, "clear", cfg.occupancy_plan_clear_quantile)
        plan_end = max(plan_end, learned_start)
        self.gap_audit.learned_intervals += 1
        self.gap_audit.learned_start_shift_s += cert_start - start
        self.gap_audit.learned_end_shift_s += plan_end - end
        value = (learned_start, plan_end, cert_start, cert_end)
        self.occupancy_cache[key] = value
        return value

    def _hdv_hold_dwell(self, other: _Vehicle, s_point: float, buffer: float) -> bool:
        """The stopped/braking vehicle can occupy this zone at its wait point."""
        hold = other.connection.hold_point
        return bool(
            other.vehicle_type != "ICV" and hold > 0.0
            and s_point - buffer <= hold + 1.5
            and s_point + buffer + self.gap_config.vehicle_length_m >= hold
            and abs(other.s - hold) <= 1.5
            and other.speed < 3.0
        )

    def _yield_chain_departure(
        self, hdv: _Vehicle, vehicles: Mapping[str, _Vehicle], now: float
    ) -> float:
        """Lower bound on when a waiting HDV can cross its hold point.

        A right-of-way-obeying driver stopped at its hold point cannot depart
        into a conflict point that a higher-priority vehicle will occupy before
        the HDV could clear it with its minimum accepted gap. The bound uses
        the *fastest* clearance of those vehicles (exact plans for ICVs), so it
        never over-estimates the HDV's departure.
        """

        assert self.geometry is not None
        cfg = self.gap_config
        a = cfg.hdv_max_acceleration_mps2
        hold = max(hdv.s, hdv.connection.hold_point)
        depart = now + (cfg.yield_chain_reaction_s if hdv.speed < 0.5 else 0.0)
        foes = []
        for other in vehicles.values():
            if other.vehicle_id == hdv.vehicle_id:
                continue
            if not self.geometry.yields(hdv.connection, other.connection):
                continue
            points = self.geometry.conflicts.get((hdv.connection.from_lane, other.connection.from_lane))
            if not points:
                continue
            plan = self.plans.get(other.vehicle_id)
            if plan is None and other.speed < 0.5:
                continue  # a waiting foe does not bind the HDV
            for s_h, s_o, _merge, b_h, b_o in points:
                if other.s - cfg.vehicle_length_m > s_o + b_o:
                    continue
                if s_h - b_h < hdv.s:
                    continue  # already at/through this conflict point
                if plan is not None:
                    arrive = plan.time_at(s_o - b_o, now, other)
                    clear = plan.time_at(s_o + b_o + cfg.vehicle_length_m, now, other)
                else:
                    arrive = now + _travel_time(
                        s_o - b_o - other.s, other.speed, cfg.hdv_max_acceleration_mps2,
                        cfg.maximum_speed_mps,
                    )
                    clear = now + _travel_time(
                        s_o + b_o + cfg.vehicle_length_m - other.s,
                        other.speed,
                        cfg.hdv_max_acceleration_mps2,
                        cfg.maximum_speed_mps,
                    )
                foes.append((arrive, clear, s_h, b_h))
        for arrive, clear, s_h, b_h in sorted(foes):
            pass_clear = depart + _travel_time(
                s_h + b_h + cfg.vehicle_length_m - hold, hdv.speed, a, cfg.maximum_speed_mps
            )
            if pass_clear + cfg.yield_chain_minimum_gap_s <= arrive:
                continue  # the HDV could legally go first
            reach = _travel_time(s_h - b_h - hold, hdv.speed, a, cfg.maximum_speed_mps)
            depart = max(depart, clear - reach)
        return depart

    def _rl_positive_delay_bound(self, vehicle: _Vehicle, free_flow: float, shift: float) -> float:
        """Finite voluntary delay; physical and conflict bounds still follow."""
        if shift <= 0:
            return free_flow
        if self.gap_config.rl_delay_reference == 'receding_v2':
            return free_flow + shift
        if vehicle.vehicle_type != 'ICV' or vehicle.vehicle_id not in self.managed_ids:
            return free_flow
        reference = self.rl_entry_reference.setdefault(vehicle.vehicle_id,free_flow)
        return max(free_flow,reference+min(shift,self.gap_config.rl_delay_max_s))

    def _reservation_window_start(self, start):
        """CGC may use either safe side of a predecessor's occupancy window."""
        return start

    def _plan_vehicle(
        self,
        vehicle: _Vehicle,
        vehicles: Mapping[str, _Vehicle],
        now: float,
    ) -> tuple[_Plan, set[str], bool, bool]:
        assert self.geometry is not None
        cfg = self.gap_config
        geometry = self.geometry
        conn = vehicle.connection
        dt = float(self.timing.vehicle_decision_interval)
        a = cfg.icv_plan_acceleration_mps2
        vlim = self._inside_limit(vehicle)
        hold = vehicle.planning_hold
        distance = max(0.0, hold - vehicle.s)
        free_flow = self._free_flow_time(vehicle, now)
        committed = self._committed(vehicle)
        past_hold = vehicle.s >= hold - 1.0e-6
        if (
            cfg.hold_overshoot_tolerance_m > 0.0
            and hold > 0.0
            and vehicle.speed < 4.0
            and vehicle.s < hold + cfg.hold_overshoot_tolerance_m
            and vehicle.vehicle_id not in self.committed_certified
        ):
            past_hold = False

        # Forbidden windows: (s_self, start, end) in absolute time of the self
        # front reaching s_self - buffer / rear clearing s_self + buffer + L.
        # (self entry s, self exit s, foe occupancy start, end, separation, foe id)
        # (s_in, s_out, foe start, foe end, margin ahead, foe id, margin behind)
        windows: list[tuple[float, float, float, float, float, str, float]] = []
        # Same windows with the bounded-trust HDV entry bound (certificate).
        cert_windows: list[tuple[float, float, float, float, float, str, float]] = []
        blockers: set[str] = set()
        lower_bound = free_flow
        if self.rl_delay and not committed and not vehicle.inside:
            shift=self.rl_delay.get(vehicle.vehicle_id,0.0)
            if cfg.rl_bilateral_enabled and shift<0:
                fraction=min(-shift/cfg.rl_rush_max_s,1.0)
                a=a+fraction*max(0.0,cfg.rl_rush_acceleration_max_mps2-a)
                earliest=now+_approach_free_time(distance,vehicle.speed,a,cfg.plan_deceleration_mps2,
                                                cfg.maximum_speed_mps,vlim)
                lower_bound=max(earliest,free_flow+shift)
            else:
                lower_bound=self._rl_positive_delay_bound(vehicle,free_flow,shift)
        reciprocal = getattr(self, '_reciprocal_shifts', None)
        if reciprocal is not None and vehicle.vehicle_id in reciprocal and not committed and not vehicle.inside:
            shift = reciprocal[vehicle.vehicle_id]
            a = min(cfg.icv_max_acceleration_mps2, max(a, cfg.icv_max_acceleration_mps2 if shift < 0 else a))
            earliest = now + _approach_free_time(distance, vehicle.speed, a, cfg.plan_deceleration_mps2, cfg.maximum_speed_mps, vlim)
            lower_bound = max(earliest, free_flow + shift)
        target = getattr(self, '_reciprocal_targets', {}).get(vehicle.vehicle_id)
        if cfg.reciprocal_passby_enabled and target is not None and not past_hold:
            a = cfg.icv_max_acceleration_mps2
            earliest = now + _approach_free_time(distance, vehicle.speed, a, cfg.plan_deceleration_mps2,
                                                  cfg.maximum_speed_mps, vlim)
            lower_bound = max(earliest, target)
        for other in vehicles.values():
            if other.vehicle_id == vehicle.vehicle_id:
                continue
            # Same-lane leader before the hold point.
            if (
                not vehicle.inside
                and other.connection.from_lane == conn.from_lane
                and other.s > vehicle.s
                and other.s < hold + cfg.vehicle_length_m
            ):
                leader_plan = self.plans.get(other.vehicle_id)
                if leader_plan is not None:
                    leader_entry = (leader_plan.time_at(hold, now, other) if cfg.preconflict_hold_guard
                                    else leader_plan.entry_time)
                else:
                    leader_entry = now + _travel_time(
                        hold - other.s, other.speed, cfg.hdv_nominal_acceleration_mps2,
                        cfg.maximum_speed_mps,
                    ) + (0.0 if other.speed > 0.5 else cfg.stopped_start_delay_s)
                if other.s < hold:
                    lower_bound = max(lower_bound, leader_entry + cfg.same_lane_headway_s)
                continue
            points = geometry.conflicts.get((conn.from_lane, other.connection.from_lane))
            if not points:
                continue
            other_plan = self.plans.get(other.vehicle_id)
            other_committed = _physically_committed(
                other, cfg, reaction_s=0.5 if other.vehicle_type != "ICV" else 0.2
            )
            if (
                cfg.hdv_yield_needs_irreversible
                and other_committed
                and other.vehicle_type != "ICV"
                and not other.inside
                and other.s < other.connection.hold_point
                and geometry.yields(other.connection, conn)
                and not _irreversibly_entered(other, hard_deceleration_mps2=cfg.hdv_yield_stop_deceleration_mps2)
            ):
                # The HDV must yield to this ICV by law and can still stop: an
                # ICV that slows for it starts a mutual wait.
                other_committed = False
            if other.vehicle_type == "ICV" and other.vehicle_id in self.plans:
                precedence = True  # planned earlier in statutory/FCFS order
            elif other.vehicle_type == "ICV" and other.vehicle_id in self.managed_ids:
                # Not yet planned: lower in order. Only its commitment binds us.
                precedence = other_committed and (
                    not committed
                    or (cfg.entered_icv_binds_committed and other.s >= other.planning_hold)
                    or (cfg.committed_needs_irreversible and not _irreversibly_entered(vehicle))
                )
            else:
                # HDVs and ICVs outside the control zone are not planned here.
                precedence = (
                    other_committed
                    or geometry.yields(conn, other.connection)
                    or (
                        not geometry.yields(other.connection, conn)
                        and other.s > vehicle.s
                    )
                )
                if committed and not other_committed and not geometry.yields(conn, other.connection):
                    precedence = False
            if cfg.observed_occupancy_guard and any(
                vehicle.s <= s_self + b_self + cfg.vehicle_length_m
                and _occupies_conflict(other, s_other, b_other, cfg.vehicle_length_m)
                for s_self, s_other, _merge, b_self, b_other in points
            ):
                # A stopped left-turner can overlap a crossing before its
                # internal hold point, so commitment/priority cannot exclude it.
                precedence = True
            if cfg.observed_occupancy_guard and other.inside and any(self._hdv_hold_dwell(other, s, b) for _, s, _, _, b in points):
                precedence = True
            if (
                not precedence
                and self.yield_model is not None
                and other.vehicle_type != "ICV"
                and not committed
                and self._predicted_intrusion(other, vehicle, points, now)
            ):
                precedence = True
            if not precedence:
                # A yielding HDV left-turner still needs its internal foe lanes
                # free while it is too close to stop comfortably.
                if cfg.internal_foe_entry_window and other.vehicle_type != "ICV" and not committed:
                    s_out = max(s + b + cfg.vehicle_length_m for s, _o, _m, b, _b in points)
                    foe_window = self._internal_foe_window(vehicle, other, None, s_out, now)
                    if foe_window is not None:
                        windows.append(foe_window)
                        cert_windows.append(foe_window)
                continue
            for s_self, s_other, merge, b_self, b_other in points:
                s_in = s_self - b_self
                s_out = s_self + b_self + cfg.vehicle_length_m
                if vehicle.s > s_out:
                    continue
                if other.s - cfg.vehicle_length_m > s_other + b_other:
                    continue
                if other_plan is not None:
                    start = other_plan.time_at(s_other - b_other, now, other)
                    end = other_plan.time_at(
                        s_other + b_other + cfg.vehicle_length_m, now, other
                    )
                    margin = cfg.merge_headway_s if merge else cfg.pet_icv_s
                    start = self._reservation_window_start(start)
                    cert_start, cert_end = start, end
                else:
                    start, end = self._hdv_interval(
                        other, s_other, now, vehicles, buffer=b_other
                    )
                    used_start, used_end = start, end
                    cert_start, cert_end = start, end
                    if self.occupancy_model is not None and other.vehicle_type != "ICV":
                        used_start, used_end, cert_start, cert_end = self._learned_interval(
                            other, s_other, b_other, merge, now, vehicles, start, end
                        )
                    if self._log_intervals_now and other.vehicle_type != "ICV":
                        key = (round(now, 1), other.vehicle_id, round(s_other, 2))
                        if key not in self.hdv_interval_rows:
                            # Features always carry the analytical interval.
                            features = hdv_context_features(
                                self, other, s_other, b_other, merge, now, vehicles, start, end
                            )
                            self.hdv_interval_rows[key] = (
                                vehicle.vehicle_id, round(b_other, 2), int(merge),
                                round(start, 3), round(end, 3),
                                round(used_start, 3), round(used_end, 3),
                            ) + tuple(round(float(f), 3) for f in features)
                    start, end = used_start, used_end
                    if other.vehicle_type == "ICV":
                        margin = cfg.merge_headway_s if merge else cfg.pet_icv_s
                    else:
                        margin = cfg.merge_headway_s if merge else cfg.pet_hdv_s
                if cfg.observed_occupancy_guard and _occupies_conflict(
                    other, s_other, b_other, cfg.vehicle_length_m
                ):
                    start = cert_start = min(now, start, cert_start)
                    if other.speed < 0.5:
                        # Its lower-priority or nonexistent plan does not prove
                        # that this occupied area will clear. Recheck next tick.
                        end = cert_end = math.inf
                if self.policy_rules is not None and self.policy_rules.margin_rules:
                    margin += self.policy_rules.extra_margin(self._policy_static_features(vehicle))
                if self.operators_custom:
                    margin += self.pet_extra.get(vehicle.vehicle_id, 0.0)  # in [0, 1]: only grows
                behind = margin
                if (
                    cfg.pet_behind_committed_hdv_s is not None
                    and other_plan is None
                    and other.vehicle_type != "ICV"
                    and not merge
                    and _irreversibly_entered(other)
                ):
                    behind = min(margin, cfg.pet_behind_committed_hdv_s)
                windows.append((s_in, s_out, start, end, margin, other.vehicle_id, behind))
                cert_windows.append((s_in, s_out, cert_start, cert_end, margin, other.vehicle_id, behind))
                if cfg.internal_foe_entry_window and (other_plan is not None or other.vehicle_type != "ICV"):
                    foe_window = self._internal_foe_window(vehicle, other, other_plan, s_out, now)
                    if foe_window is not None:
                        windows.append(foe_window)
                        cert_windows.append(foe_window)
                if merge and vehicle.s < hold and other.s < s_other:
                    # Merge-entry window. A driver treats a vehicle that has
                    # already entered a merging movement as its future leader.
                    # Entering the junction is therefore safe only well before
                    # the foe (so this vehicle is ahead at the merge) or after
                    # the foe has itself entered the junction.
                    foe_speed = max(other.speed, 5.0)
                    lead = (s_self - hold + cfg.vehicle_length_m + cfg.merge_entry_gap_m) / foe_speed
                    foe_hold = other.connection.hold_point
                    if other.s >= foe_hold:
                        foe_entered = (
                            self.passed_hold_time.get(other.vehicle_id, now)
                            if cfg.merge_entry_from_observed_entry
                            else now
                        )
                    elif other_plan is not None:
                        foe_entered = other_plan.time_at(foe_hold + cfg.vehicle_length_m, now, other)
                    else:
                        foe_entered = self._hdv_interval(
                            other, foe_hold, now, vehicles, buffer=0.0
                        )[1]
                    entry_margin = cfg.merge_entry_margin_s
                    windows.append(
                        (hold, hold, start - lead, foe_entered, entry_margin, other.vehicle_id, entry_margin)
                    )
                    cert_windows.append(
                        (hold, hold, cert_start - lead, foe_entered, entry_margin, other.vehicle_id, entry_margin)
                    )

        if past_hold:
            # Committed through the hold point: evaluate the free trajectory.
            plan = _Plan(
                entry_time=now,
                entry_speed=vehicle.speed,
                hold_point=hold,
                acceleration=a,
                speed_limit=vlim,
                free_flow_entry_time=now,
                next_speed=min(vlim, vehicle.speed + a * dt),
                feasible=True,
            )
            certificate = self._clear_of_windows(plan, vehicle, now, cert_windows, blockers)
            hard_ok = certificate or self._clear_of_windows(
                plan, vehicle, now, cert_windows, set(), floor=cfg.hard_pet_floor_s
            )
            return plan, blockers, certificate, hard_ok

        step = cfg.search_step_s
        # With a negative shift, a may be larger than the nominal acceleration.
        # Reusing nominal free_flow here would silently clamp away the rush action.
        physical_earliest=now+_approach_free_time(distance,vehicle.speed,a,cfg.plan_deceleration_mps2,
                                                 cfg.maximum_speed_mps,vlim)
        start_time = max(physical_earliest, lower_bound)
        count = int(cfg.search_horizon_s / step) + 1
        candidates = start_time + step * np.arange(count)
        tau = candidates - now
        entry_speed, next_speed = _approach_profiles(
            v0=vehicle.speed,
            distance=distance,
            tau=tau,
            a=a,
            b=cfg.plan_deceleration_mps2,
            vmax=cfg.maximum_speed_mps,
            dt=dt,
        )
        entry_speed, next_speed, reachable = _limit_approach_endpoint(
            entry_speed, next_speed, entry_cap=vlim, v0=vehicle.speed, distance=distance,
            tau=tau, a=a, b=cfg.plan_deceleration_mps2, vmax=cfg.maximum_speed_mps, dt=dt)
        ok = reachable.copy()
        extra = cfg.certificate_extra_margin_s
        native_ok = reachable.copy()
        per_window: list[tuple[str, np.ndarray]] = []
        for s_in, s_out, start, end, margin, _other_id, behind in windows:
            if s_out < hold:
                continue
            t_in = candidates + _travel_time_array(s_in - hold, entry_speed, a, vlim)
            # Clearance is evaluated with the same conservative acceleration
            # as the certificate, so a selected plan is also certifiable.
            t_out = candidates + _travel_time_array(
                s_out - hold,
                entry_speed,
                cfg.certificate_acceleration_factor * a,
                vlim,
            )
            window_ok = (t_out <= start - margin - extra) | (t_in >= end + behind + extra)
            ok &= window_ok
            if cfg.plan_log:
                per_window.append((_other_id, window_ok))
            # Native-counterfactual proxy: SUMO-like 1 s gap acceptance with
            # nominal (not conservative) clearance.
            t_out_nominal = candidates + _travel_time_array(s_out - hold, entry_speed, a, vlim)
            gap = cfg.native_proxy_gap_s
            native_ok &= (t_out_nominal <= start - gap) | (t_in >= end + gap)
        index = int(np.argmax(ok)) if ok.any() else -1
        feasible = index >= 0
        binding: list[str] = []
        if cfg.plan_log:
            # Who pushed the entry time back: windows still closed one search
            # step earlier, or the same-lane leader when nothing else binds.
            previous = index - 1 if index > 0 else (count - 1 if index < 0 else -1)
            binding = sorted({oid for oid, w in per_window if previous >= 0 and not w[previous]})
            if not binding and start_time > free_flow + 0.05:
                shift = self.rl_delay.get(vehicle.vehicle_id,0.0)
                residual_bound = self._rl_positive_delay_bound(vehicle,free_flow,shift)
                binding = ["__rl_delay__" if shift>0 and residual_bound>=start_time-1e-6 else "__leader__"]
        if not feasible:
            index = count - 1
        plan = _Plan(
            entry_time=float(candidates[index]),
            entry_speed=float(entry_speed[index]),
            hold_point=hold,
            acceleration=a,
            speed_limit=vlim,
            free_flow_entry_time=free_flow,
            next_speed=float(next_speed[index]),
            feasible=feasible,
            binding_vehicle_ids=tuple(binding),
        )
        if not feasible:
            # Hold at the stop line; SUMO arbitration remains in force.
            plan.entry_speed = 0.0
            plan.next_speed = float(
                max(0.0, vehicle.speed - max(cfg.plan_deceleration_mps2, vehicle.speed ** 2 / max(2.0 * distance, 0.1)) * dt)
            )
        native_entry = float(candidates[int(np.argmax(native_ok))]) if native_ok.any() else math.inf
        if self._pass_proxy is not None:
            self._pass_proxy[vehicle.vehicle_id] = native_entry
        else:
            self.native_proxy_entry[vehicle.vehicle_id] = native_entry
        certificate = False
        if feasible and plan.entry_time <= now + max(dt, distance / max(vehicle.speed, 1.0)) + 2.0:
            certificate = self._certify(plan, vehicle, vehicles, now, cert_windows, blockers)
        else:
            for _si, _so, start, end, _margin, other_id, _behind in windows:
                if start < plan.entry_time + 10.0:
                    blockers.add(other_id)
        hard_ok = certificate or (
            committed
            and self._clear_of_windows(
                plan, vehicle, now, cert_windows, set(), floor=cfg.hard_pet_floor_s
            )
        )
        return plan, blockers, certificate, hard_ok

    def _certify(
        self,
        plan: _Plan,
        vehicle: _Vehicle,
        vehicles: Mapping[str, _Vehicle],
        now: float,
        windows: Sequence[tuple[float, float, float, float, float, str, float]],
        blockers: set[str],
    ) -> bool:
        cfg = self.gap_config
        # The vehicle must be free to execute its plan: no slow leader between
        # it and the hold point.
        conn = vehicle.connection
        for other in vehicles.values():
            if (
                other.vehicle_id != vehicle.vehicle_id
                and other.connection.from_lane == conn.from_lane
                and other.s > vehicle.s
                and other.s - vehicle.s < cfg.minimum_leader_clear_gap_m
                and other.s < vehicle.planning_hold + cfg.vehicle_length_m + cfg.conflict_buffer_m
                and other.speed < max(3.0, 0.7 * vehicle.speed)
            ):
                blockers.add(other.vehicle_id)
                return False
        return self._clear_of_windows(plan, vehicle, now, windows, blockers)

    def _clear_of_windows(
        self,
        plan: _Plan,
        vehicle: _Vehicle,
        now: float,
        windows: Sequence[tuple[float, float, float, float, float, str, float]],
        blockers: set[str],
        *,
        floor: float | None = None,
    ) -> bool:
        cfg = self.gap_config
        slow = _Plan(
            **{**plan.__dict__, "acceleration": cfg.certificate_acceleration_factor * plan.acceleration}
        )
        ok = True
        for s_in, s_out, start, end, margin, other_id, behind in windows:
            if s_out < vehicle.s:
                continue
            gap = margin if floor is None else min(margin, floor)
            gap_behind = behind if floor is None else min(behind, floor)
            t_in = plan.time_at(s_in, now, vehicle)
            t_out = slow.time_at(s_out, now, vehicle)
            if not (t_out + gap <= start or t_in - gap_behind >= end):
                blockers.add(other_id)
                ok = False
        return ok

    def _internal_foe_window(
        self, vehicle: _Vehicle, other: _Vehicle, other_plan: _Plan | None, s_out: float, now: float
    ) -> tuple[float, float, float, float, float, str, float] | None:
        """Window keeping ``vehicle`` off ``other``'s internal-junction foe lanes.

        ``other`` decides at its wait position whether to stop; once it is
        closer than its comfortable stopping time it needs those lanes free
        until it has passed the wait position.
        """

        assert self.geometry is not None
        cfg = self.gap_config
        conn = other.connection
        if conn.hold_point <= 0.0 or other.s >= conn.hold_point + 1.5 or len(conn.internal) < 2:
            return None
        if vehicle.speed >= cfg.internal_foe_slow_speed_mps or vehicle.distance >= cfg.internal_foe_near_m:
            return None
        foes = self.geometry.internal_foes.get(conn.internal[1], frozenset())
        own = vehicle.connection
        offsets = [
            own.offsets[i] for i, lane in enumerate(own.internal) if lane in foes
        ]
        if not offsets:
            return None
        s_in = max(min(offsets), own.hold_point)
        if vehicle.s > s_in:
            return None  # already on the foe lane; the cap handles this case
        # Time spent inside the stopping distance v^2/(2b) at constant speed.
        if other_plan is not None:
            hold_time, speed = other_plan.entry_time, other_plan.entry_speed
            if other_plan.hold_point != conn.hold_point:
                # SUMO evaluates this foe lane at its physical internal wait position.
                hold_time = other_plan.time_at(conn.hold_point, now, other)
                start_s, start_speed = ((other.s, other.speed) if other.s >= other_plan.hold_point
                                        else (other_plan.hold_point, other_plan.entry_speed))
                speed = min(other_plan.speed_limit, math.sqrt(
                    start_speed ** 2 + 2 * other_plan.acceleration * max(0., conn.hold_point - start_s)))
        else:
            if other.speed < 3.0:
                points = self.geometry.conflicts.get((own.from_lane, conn.from_lane), ())
                dwelling = [(s, b) for _, s, _, _, b in points if self._hdv_hold_dwell(other, s, b)]
                if not dwelling:
                    return None
                begin = min(now + _travel_time(s-b-other.s, other.speed,
                            cfg.hdv_max_acceleration_mps2, cfg.maximum_speed_mps) for s,b in dwelling)
                margin = cfg.merge_entry_margin_s
                return (s_in, s_out, begin, math.inf, margin, other.vehicle_id, margin)
            hold_time = now + (conn.hold_point - other.s) / other.speed
            speed = other.speed
        decide = speed / (2.0 * cfg.internal_junction_approach_deceleration_mps2)
        margin = cfg.merge_entry_margin_s
        return (s_in, s_out, hold_time - decide, hold_time, margin, other.vehicle_id, margin)

    def _internal_foes_before_crossing(self, vehicle: _Vehicle) -> list[_Vehicle]:
        """Vehicles on the internal foe lanes that have not passed our path."""

        assert self.geometry is not None
        cfg = self.gap_config
        conn = vehicle.connection
        foes = self.geometry.internal_foes.get(conn.internal[1], frozenset())
        result = []
        for other in self.gap_vehicles.values():
            if other.vehicle_id == vehicle.vehicle_id or other.lane_id not in foes:
                continue
            points = self.geometry.conflicts.get((conn.from_lane, other.connection.from_lane), ())
            if any(
                other.s - cfg.vehicle_length_m <= s_other + b_other
                for _s_self, s_other, _merge, _b_self, b_other in points
            ):
                result.append(other)
        return result

    def _internal_foes_certified(self, vehicle_id: str) -> bool:
        vehicle = self.gap_vehicles.get(vehicle_id)
        if vehicle is None or len(vehicle.connection.internal) < 2:
            return False
        return all(
            other.vehicle_type == "ICV" and other.vehicle_id in self.certified
            for other in self._internal_foes_before_crossing(vehicle)
        )

    def _internal_junction_cap(self, vehicle_id: str) -> float | None:
        """Cautious approach to an occupied internal junction.

        A left-turner waiting at SUMO's internal junction must yield to every
        vehicle on that junction's foe lanes. While such a lane is occupied,
        approach the waiting position at a speed from which a comfortable stop
        is possible, so SUMO never has to brake hard there.
        """

        assert self.geometry is not None
        vehicle = self.gap_vehicles.get(vehicle_id)
        if vehicle is None:
            return None
        conn = vehicle.connection
        hold = conn.hold_point
        if hold <= 0.0 or vehicle.s >= hold or len(conn.internal) < 2:
            return None
        cfg = self.gap_config
        if not self._internal_foes_before_crossing(vehicle):
            return None
        room = max(0.0, hold - vehicle.s - 0.5)
        return math.sqrt(2.0 * cfg.internal_junction_approach_deceleration_mps2 * room)

    def _in_junction_hdv_cap(self, vehicle_id: str, now: float) -> float | None:
        """Recheck downstream swept zones after entry, using live HDVs only.

        A released entry plan is not permission to traverse an occupied arc.
        Reserve a reaction step and stop 1.5 m before each threatened zone.
        No learned prediction is allowed to delay a physical HDV arrival here.
        """
        vehicle = self.gap_vehicles.get(vehicle_id)
        if vehicle is None or vehicle.vehicle_type not in ("ICV", "NATIVE_ICV"):
            return None
        cfg = self.gap_config
        cap = None
        dt = float(self.timing.vehicle_decision_interval)
        decel = cfg.internal_junction_approach_deceleration_mps2
        for other in self.gap_vehicles.values():
            if other.vehicle_type in ("ICV", "NATIVE_ICV"):
                continue
            points = self.geometry.conflicts.get((vehicle.connection.from_lane, other.connection.from_lane), ())
            for s_self, s_other, merge, b_self, b_other in points:
                entry = s_self - b_self
                bay_nose = (other.connection.hold_point > 0.0
                            and s_other - b_other <= other.connection.hold_point + 1.5
                            and s_other + b_other + cfg.vehicle_length_m >= other.connection.hold_point)
                # Do not enter a foe lane and then stop in front of the HDV's
                # waiting bay: native HDV yielding would prevent it clearing.
                # Reserve before junction entry while that choice still exists.
                upstream = not vehicle.inside
                # A vehicle must be able to traverse its remaining path, not
                # merely reach a bay-nose conflict. Otherwise a straight HDV
                # can stop it inside a native left-turn foe lane, trapping a
                # later left-turn HDV and the ICV in a physical mutual wait.
                if entry <= vehicle.s + 1.0 or other.s > s_other + b_other + cfg.vehicle_length_m:
                    continue
                occupied = _occupies_conflict(other, s_other, b_other, cfg.vehicle_length_m)
                corridor = getattr(self.geometry, 'live_swept_corridor', None)
                yielding_at_bay = (other.speed < .5 and other.connection.hold_point > 0.
                    and other.s <= other.connection.hold_point + .15
                    and self.geometry.yields(other.connection, vehicle.connection))
                if (yielding_at_bay and corridor is not None
                        and not corridor.intrudes(vehicle, other, dt, cfg.hdv_max_acceleration_mps2)):
                    # A stationary yielding body outside the entire remaining
                    # swept corridor cannot be an infinite physical obstacle.
                    continue
                stopping = other.speed * dt + other.speed ** 2 / (2.0 * cfg.hdv_yield_stop_deceleration_mps2)
                entering = other.speed >= .5 and s_other - b_other - other.s <= stopping + .5
                # Native yielding before a zone is not occupancy. In particular,
                # a stationary HDV with room to stop must not trap its priority
                # ICV by an imagined maximum-acceleration departure.
                advancing_to_conflict = upstream and other.speed >= .5
                if not occupied and not entering and not advancing_to_conflict:
                    continue
                t_enter = now + _travel_time(s_other - b_other - other.s, other.speed,
                                             cfg.hdv_max_acceleration_mps2, cfg.maximum_speed_mps)
                _, t_clear = self._hdv_interval(other, s_other, now, self.gap_vehicles, buffer=b_other)
                if bay_nose and other.s <= other.connection.hold_point + 1.5:
                    # This HDV may brake to its native wait position. Constant
                    # acceleration to clearance is not a physical guarantee.
                    t_clear = math.inf
                if _occupies_conflict(other, s_other, b_other, cfg.vehicle_length_m) and other.speed < 3.0:
                    t_clear = math.inf
                own_enter = now + _travel_time(entry - vehicle.s, vehicle.speed,
                                               cfg.icv_plan_acceleration_mps2, self._inside_limit(vehicle))
                own_clear = now + _travel_time(s_self + b_self + cfg.vehicle_length_m - vehicle.s,
                                               vehicle.speed, cfg.certificate_acceleration_factor * cfg.icv_plan_acceleration_mps2,
                                               self._inside_limit(vehicle))
                margin = cfg.merge_headway_s if merge else cfg.hard_pet_floor_s
                if own_clear + margin <= t_enter or own_enter >= t_clear + margin:
                    continue
                stop_at = min(0.0, vehicle.connection.hold_point) if upstream else entry - 1.5
                room = max(0.0, stop_at - vehicle.s - (0.5 if upstream else 0.0))
                safe = max(0.0, math.sqrt((decel * dt) ** 2 + 2.0 * decel * room) - decel * dt)
                cap = safe if cap is None else min(cap, safe)
        return cap

    def _staged_speed(self, row: Mapping[str, Any], plan: _Plan) -> float:
        """Do not crawl far upstream for an uncertain future slot.

        Keep at least the speed from which the vehicle can still stop at the
        staging point near the line. Waiting near the line keeps every earlier
        gap reachable; crawling upstream forfeits them and blocks followers.
        """

        cfg = self.gap_config
        speed = float(plan.next_speed)
        if not cfg.staging_enabled:
            return speed
        distance = float(row["distance_to_stop_line"])
        floor = math.sqrt(
            2.0 * cfg.staging_deceleration_mps2 * max(0.0, distance - cfg.staging_distance_m)
        )
        return min(cfg.maximum_speed_mps, max(speed, floor))

    def _set_speed_mode(self, libsumo: Any, vehicle_id: str, mode: int) -> None:
        if self.speed_modes.get(vehicle_id) == mode:
            return
        try:
            libsumo.vehicle.setSpeedMode(vehicle_id, mode)
            self.speed_modes[vehicle_id] = mode
        except Exception:
            self.speed_modes.pop(vehicle_id, None)

    def _release(self, libsumo: Any, vehicle_id: str) -> bool:
        self._set_speed_mode(libsumo, vehicle_id, SPEED_MODE_NATIVE)
        try:
            libsumo.vehicle.setSpeed(vehicle_id, -1.0)
            released = True
        except Exception:
            released = False
        self.commanded.discard(vehicle_id)
        self.certified.discard(vehicle_id)
        self.committed_certified.discard(vehicle_id)
        return released
