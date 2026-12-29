from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import hashlib
import math
import os
from pathlib import Path
import pickle
from typing import Any, Callable, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class SupervisorConfig:
    deadlock_speed_threshold: float = 0.1
    deadlock_consecutive_steps: int = 120
    plateau_evaluation_windows: int = 10
    minimum_reward_improvement: float = 1.0e-3
    maximum_icv_wait_seconds: float = 60.0
    starvation_clear_gap_consecutive_steps: int = 2
    unnecessary_wait_consecutive_steps: int = 25
    unnecessary_wait_stopline_distance: float = 3.0
    starvation_guard_maximum_consecutive_steps: int = 150
    reservation_slot_denial_consecutive_steps: int = 25
    authorized_stop_consecutive_steps: int = 50
    authorized_stop_speed_threshold: float = 0.1
    authorized_stopline_distance: float = 3.0
    maximum_reservation_retime_count: int = 8
    maximum_reservation_schedule_shift_seconds: float = 12.0
    # Absolute waiting time is useful as a fail-fast guard in sparse unit and
    # low-flow development scenarios.  It is not a valid failure definition
    # for saturated unsignalized traffic, where a vehicle can wait longer than
    # the threshold behind a legally preferred stream.  High-flow training and
    # exact-route paired evaluation disable this guard and rely on the
    # vehicle-specific continuously-clear-gap checks in ``observe_icv_efficiency``.
    enforce_absolute_icv_wait_gate: bool = True
    # A SUMO emergency-braking warning remains an absolute fail-fast signal in
    # sparse development. Saturated exact-route studies may instead complete
    # the episode and judge warning-level braking together with trajectory
    # emergency deceleration and critical encounters against the native pair.
    # Collisions and teleports remain hard failures elsewhere.
    enforce_absolute_sumo_emergency_braking_gate: bool = True
    enforce_absolute_icv_surrogate_gate: bool = True

    def __post_init__(self) -> None:
        if self.deadlock_speed_threshold < 0.0:
            raise ValueError("deadlock_speed_threshold must be non-negative.")
        if self.maximum_icv_wait_seconds <= 0.0:
            raise ValueError("maximum_icv_wait_seconds must be positive.")
        if self.unnecessary_wait_stopline_distance <= 0.0:
            raise ValueError("unnecessary_wait_stopline_distance must be positive.")
        if (
            self.authorized_stop_speed_threshold < 0.0
            or self.authorized_stopline_distance <= 0.0
            or self.maximum_reservation_schedule_shift_seconds <= 0.0
        ):
            raise ValueError("Authorized-stop supervision thresholds are invalid.")
        if (
            self.deadlock_consecutive_steps <= 0
            or self.plateau_evaluation_windows < 2
            or self.starvation_clear_gap_consecutive_steps <= 0
            or self.unnecessary_wait_consecutive_steps <= 0
            or self.starvation_guard_maximum_consecutive_steps <= 0
            or self.reservation_slot_denial_consecutive_steps <= 0
            or self.authorized_stop_consecutive_steps <= 0
            or self.maximum_reservation_retime_count <= 0
        ):
            raise ValueError("Supervisor windows must be positive and non-trivial.")
        if not isinstance(self.enforce_absolute_icv_wait_gate, bool):
            raise ValueError("enforce_absolute_icv_wait_gate must be boolean.")
        if not isinstance(self.enforce_absolute_sumo_emergency_braking_gate, bool):
            raise ValueError(
                "enforce_absolute_sumo_emergency_braking_gate must be boolean."
            )
        if not isinstance(self.enforce_absolute_icv_surrogate_gate, bool):
            raise ValueError("enforce_absolute_icv_surrogate_gate must be boolean.")


@dataclass(frozen=True)
class FailureEvent:
    code: str
    step: int
    message: str
    snapshot: Mapping[str, Any]


class CheckpointBackend(Protocol):
    def save(self, name: str, payload: Mapping[str, Any]) -> str:
        ...

    def restore(self, checkpoint_ref: str) -> Mapping[str, Any]:
        ...


class AtomicCheckpointStore:
    """Pickle-based atomic store with content hash verification."""

    schema_version = "hierarchical_training_checkpoint_v1"

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, payload: Mapping[str, Any]) -> str:
        if not name or "/" in name or ".." in name:
            raise ValueError("Checkpoint name must be a single safe path component.")
        directory = self.root / name
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "checkpoint.pkl"
        temporary = directory / "checkpoint.pkl.tmp"
        wrapped = {"schema_version": self.schema_version, "payload": dict(payload)}
        with temporary.open("wb") as handle:
            pickle.dump(wrapped, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(checkpoint)
        manifest = {
            "schema_version": self.schema_version,
            "sha256": _sha256(checkpoint),
            "checkpoint": str(checkpoint),
        }
        manifest_tmp = directory / "manifest.json.tmp"
        manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        manifest_tmp.replace(directory / "manifest.json")
        return str(directory)

    def restore(self, checkpoint_ref: str) -> Mapping[str, Any]:
        directory = Path(checkpoint_ref)
        checkpoint = directory / "checkpoint.pkl"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != self.schema_version:
            raise ValueError("Unsupported training checkpoint schema.")
        if _sha256(checkpoint) != manifest.get("sha256"):
            raise ValueError("Training checkpoint hash mismatch.")
        with checkpoint.open("rb") as handle:
            wrapped = pickle.load(handle)
        if wrapped.get("schema_version") != self.schema_version:
            raise ValueError("Checkpoint payload schema mismatch.")
        return wrapped["payload"]


class TrainingSupervisor:
    def __init__(self, output_dir: Path, config: SupervisorConfig | None = None) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or SupervisorConfig()
        self.low_speed_steps = 0
        self.reward_history: list[float] = []
        self.best_checkpoint_ref: str | None = None
        self.failure_events: list[FailureEvent] = []
        self.unnecessary_wait_steps: dict[str, int] = {}
        self.starvation_clear_gap_steps: dict[str, int] = {}
        self.starvation_guard_block_steps: dict[tuple[str, str], int] = {}
        self.reservation_slot_denial_steps: dict[str, int] = {}
        self.authorized_stop_steps: dict[str, int] = {}

    def observe_intersection(
        self,
        *,
        step: int,
        vehicle_speeds: Sequence[float],
        icv_waiting_times: Sequence[float] = (),
        snapshot: Mapping[str, Any],
    ) -> FailureEvent | None:
        if any(not math.isfinite(value) or value < 0.0 for value in vehicle_speeds):
            return self._record("invalid_speed", step, "Vehicle speed is invalid.", snapshot)
        if any(
            not math.isfinite(value) or value < 0.0 for value in icv_waiting_times
        ):
            return self._record(
                "invalid_icv_wait",
                step,
                "ICV waiting time is invalid.",
                snapshot,
            )
        maximum_icv_wait = max(icv_waiting_times, default=0.0)
        wait_is_for_active_conflict = False
        if (
            self.config.enforce_absolute_icv_wait_gate
            and maximum_icv_wait >= self.config.maximum_icv_wait_seconds
        ):
            now = float(snapshot.get("simulation_time", 0.0) or 0.0)
            for row in snapshot.get("recent_control_actions", ()):
                if not isinstance(row, Mapping):
                    continue
                if not _as_bool(row.get("grant_valid")) or _as_bool(
                    row.get("inside_conflict_zone")
                ):
                    continue
                if not _json_string_set(
                    row.get("immediate_entry_conflicting_vehicle_ids")
                ):
                    continue
                try:
                    reserved = float(row.get("grant_reserved_entry_time"))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(reserved) and 0.0 <= reserved - now <= 6.0:
                    wait_is_for_active_conflict = True
                    break
        if (
            self.config.enforce_absolute_icv_wait_gate
            and maximum_icv_wait >= self.config.maximum_icv_wait_seconds
            and not wait_is_for_active_conflict
        ):
            return self._record(
                "icv_wait_limit",
                step,
                "An ICV reached the configured episode waiting-time limit.",
                {
                    **snapshot,
                    "maximum_icv_wait_seconds": maximum_icv_wait,
                    "configured_icv_wait_limit_seconds": (
                        self.config.maximum_icv_wait_seconds
                    ),
                },
            )
        average_speed = (
            sum(vehicle_speeds) / len(vehicle_speeds)
            if vehicle_speeds
            else math.inf
        )
        imminent_safe_slot = False
        if average_speed < self.config.deadlock_speed_threshold:
            now = float(snapshot.get("simulation_time", 0.0) or 0.0)
            for row in snapshot.get("recent_control_actions", ()):
                if not isinstance(row, Mapping):
                    continue
                if not _as_bool(row.get("grant_valid")) or _as_bool(
                    row.get("inside_conflict_zone")
                ):
                    continue
                if not _as_bool(row.get("safety_allowed", True)):
                    continue
                if _json_string_set(
                    row.get("immediate_entry_conflicting_vehicle_ids")
                ):
                    continue
                try:
                    reserved = float(row.get("grant_reserved_entry_time"))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(reserved) and 0.0 <= reserved - now <= 6.0:
                    imminent_safe_slot = True
                    break
        # A near-term, conflict-free committed slot is expected low speed
        # staging, not a deadlock.  Let the vehicle reach that slot before
        # accumulating the global low-speed counter.
        if imminent_safe_slot:
            self.low_speed_steps = 0
        else:
            self.low_speed_steps = (
                self.low_speed_steps + 1
                if average_speed < self.config.deadlock_speed_threshold
                else 0
            )
        if self.low_speed_steps >= self.config.deadlock_consecutive_steps:
            return self._record(
                "deadlock",
                step,
                f"Mean intersection speed stayed below {self.config.deadlock_speed_threshold}.",
                {**snapshot, "average_speed": average_speed, "low_speed_steps": self.low_speed_steps},
            )
        return None

    def observe_icv_efficiency(
        self,
        *,
        step: int,
        control_rows: Sequence[Mapping[str, Any]],
        safety_rows: Sequence[Mapping[str, Any]],
        snapshot: Mapping[str, Any],
    ) -> FailureEvent | None:
        safety_by_vehicle = {
            str(row.get("vehicle_id")): _json_string_set(row.get("failed_checks"))
            for row in safety_rows
        }
        active_ids: set[str] = set()
        active_starvation_clear_gap_ids: set[str] = set()
        active_guard_keys: set[tuple[str, str]] = set()
        active_slot_denial_ids: set[str] = set()
        active_authorized_stop_ids: set[str] = set()
        for row in control_rows:
            vehicle_id = str(row.get("vehicle_id"))
            failed_checks = safety_by_vehicle.get(vehicle_id, set())
            hard_hdv_ids = _json_string_set(
                row.get("immediate_entry_hdv_conflict_vehicle_ids")
            )
            immediate_conflict_ids = _json_string_set(
                row.get("immediate_entry_conflicting_vehicle_ids")
            )
            unavoidable_icv_ids = _json_string_set(
                row.get(
                    "immediate_entry_unavoidable_icv_conflict_vehicle_ids"
                )
            )
            physical_hdv_ids = _json_string_set(
                row.get("immediate_entry_physical_hdv_conflict_vehicle_ids")
            )
            hdv_precedence_ids = _json_string_set(
                row.get("immediate_entry_hdv_precedence_vehicle_ids")
            )
            native_hdv_service_ids = _json_string_set(
                row.get("native_hdv_service_conflict_vehicle_ids")
            )
            non_displaceable_icv_ids = _json_string_set(
                row.get(
                    "safe_gap_non_displaceable_icv_conflict_vehicle_ids"
                )
            )
            future_schedule_blockers = _json_string_set(
                row.get("immediate_entry_future_schedule_blockers")
            )
            service_debt_predecessor_ids = _json_string_set(
                row.get("service_debt_predecessor_vehicle_ids")
            )
            immediate_failed_checks = _json_string_set(
                row.get("immediate_entry_failed_checks")
            )
            immediate_safety_blockers = immediate_failed_checks & {
                "leader_gap",
                "conflict_zone_occupied",
                "hdv_rule_conflict",
                "physical_hdv_conflict",
                "hdv_precedence",
                "downstream_blocked",
                "ttc",
                "pet",
            }
            if (
                _as_bool(
                    row.get(
                        "immediate_entry_exact_junction_foes_available"
                    )
                )
                and str(
                    row.get("immediate_entry_native_priority_open", "")
                ).lower()
                == "false"
            ):
                immediate_safety_blockers.add("native_priority_closed")
            leader_id = str(row.get("leader_id", ""))
            leader_gap_raw = row.get("leader_gap")
            close_leader_blocked = bool(
                leader_id
                and (
                    leader_gap_raw in (None, "")
                    or float(leader_gap_raw) <= 12.0
                )
            )
            request_wait = float(row.get("request_waiting_time", 0.0) or 0.0)
            retime_count = int(row.get("grant_retime_count", 0) or 0)
            delay_retime_raw = row.get("grant_delay_retime_count")
            delay_retime_count = int(
                retime_count
                if delay_retime_raw in (None, "")
                else delay_retime_raw
            )
            schedule_shift = float(
                row.get("grant_schedule_shift_seconds", 0.0) or 0.0
            )
            joint_rolling_plan = str(
                row.get("selected_phase_id", "")
            ) == "joint_spatiotemporal_plan"
            if (
                not joint_rolling_plan
                and
                _as_bool(row.get("grant_valid"))
                and not _as_bool(row.get("inside_conflict_zone"))
                and delay_retime_count
                > self.config.maximum_reservation_retime_count
                and schedule_shift
                > self.config.maximum_reservation_schedule_shift_seconds
                and not immediate_safety_blockers
                and not _as_bool(row.get("crossing_authorized"))
            ):
                return self._record(
                    "reservation_schedule_instability",
                    step,
                    "An active ICV reservation was repeatedly pushed into the future.",
                    {
                        **snapshot,
                        "vehicle_id": vehicle_id,
                        "grant_retime_count": retime_count,
                        "grant_delay_retime_count": delay_retime_count,
                        "grant_schedule_shift_seconds": schedule_shift,
                        "grant_original_reserved_entry_time": row.get(
                            "grant_original_reserved_entry_time"
                        ),
                        "grant_reserved_entry_time": row.get(
                            "grant_reserved_entry_time"
                        ),
                    },
                )
            authorized_stop = bool(
                _as_bool(row.get("crossing_authorized"))
                and not _as_bool(row.get("inside_conflict_zone"))
                and float(row.get("speed", math.inf) or 0.0)
                <= self.config.authorized_stop_speed_threshold
                and float(
                    row.get("distance_to_stop_line", math.inf) or 0.0
                )
                <= self.config.authorized_stopline_distance
                and not immediate_safety_blockers
            )
            if authorized_stop:
                active_authorized_stop_ids.add(vehicle_id)
                stopped_steps = self.authorized_stop_steps.get(vehicle_id, 0) + 1
                self.authorized_stop_steps[vehicle_id] = stopped_steps
                if stopped_steps >= self.config.authorized_stop_consecutive_steps:
                    return self._record(
                        "authorized_icv_prolonged_stop",
                        step,
                        "An authorized ICV remained stopped near the line for too long.",
                        {
                            **snapshot,
                            "vehicle_id": vehicle_id,
                            "authorized_stop_steps": stopped_steps,
                            "grant_retime_count": retime_count,
                            "grant_schedule_shift_seconds": schedule_shift,
                            "immediate_entry_failed_checks": sorted(
                                immediate_failed_checks
                            ),
                            "physical_hdv_conflict_vehicle_ids": sorted(
                                physical_hdv_ids
                            ),
                        },
                    )
            starvation_clear_gap = bool(
                request_wait >= self.config.maximum_icv_wait_seconds
                and not _as_bool(row.get("inside_conflict_zone"))
                and not _as_bool(row.get("crossing_authorized"))
                and _as_bool(row.get("immediate_entry_safe"))
                and not immediate_conflict_ids
                and not hard_hdv_ids
                and not unavoidable_icv_ids
                and not physical_hdv_ids
                and not hdv_precedence_ids
                and not native_hdv_service_ids
                and not non_displaceable_icv_ids
                # A momentarily empty conflict zone is not an executable gap
                # when the committed ST graph predicts a vehicle inside the
                # candidate's traversal interval.
                and not future_schedule_blockers
                # A later ICV held behind an unresolved older conflicting
                # request is fulfilling the service-order contract, not starved.
                and not service_debt_predecessor_ids
                # Geometric TTC/PET can be clear while SUMO's exact
                # unsignalized right-of-way is still closed by a legally
                # preferred HDV. That is a required wait, not starvation.
                and "native_priority_closed" not in immediate_safety_blockers
                # Longitudinal safety is delegated to SUMO in the integrated
                # controller, so a real queue leader need not appear as a
                # ``leader_gap`` hard-gate failure. Attribute the follower's
                # wait to that close leader directly and supervise the lane
                # head instead.
                and not close_leader_blocked
            )
            if starvation_clear_gap:
                active_starvation_clear_gap_ids.add(vehicle_id)
                clear_gap_steps = self.starvation_clear_gap_steps.get(vehicle_id, 0) + 1
                self.starvation_clear_gap_steps[vehicle_id] = clear_gap_steps
                if (
                    clear_gap_steps
                    >= self.config.starvation_clear_gap_consecutive_steps
                ):
                    return self._record(
                        "icv_starvation",
                        step,
                        "An ICV exceeded the wait limit and remained unreleased across a continuously clear gap.",
                        {
                            **snapshot,
                            "vehicle_id": vehicle_id,
                            "maximum_icv_wait_seconds": request_wait,
                            "starvation_clear_gap_steps": clear_gap_steps,
                            "immediate_entry_failed_checks": sorted(
                                immediate_failed_checks
                            ),
                            "immediate_entry_future_schedule_blockers": sorted(
                                future_schedule_blockers
                            ),
                            "service_debt_predecessor_vehicle_ids": sorted(
                                service_debt_predecessor_ids
                            ),
                        },
                    )
            guard_blocked = bool(
                _as_bool(row.get("starvation_guard_blocked"))
                and not _as_bool(row.get("grant_valid"))
                and not _as_bool(row.get("inside_conflict_zone"))
                and float(row.get("request_waiting_time", 0.0) or 0.0) > 0.0
            )
            if guard_blocked:
                protected_vehicle_id = str(
                    row.get("starvation_guard_vehicle_id", "")
                )
                guard_key = (vehicle_id, protected_vehicle_id)
                active_guard_keys.add(guard_key)
                guard_count = self.starvation_guard_block_steps.get(guard_key, 0) + 1
                self.starvation_guard_block_steps[guard_key] = guard_count
                if (
                    guard_count
                    >= self.config.starvation_guard_maximum_consecutive_steps
                ):
                    return self._record(
                        "starvation_guard_timeout",
                        step,
                        "An ICV was denied a reservation by starvation protection for too long.",
                        {
                            **snapshot,
                            "vehicle_id": vehicle_id,
                            "protected_vehicle_id": protected_vehicle_id,
                            "starvation_guard_block_steps": guard_count,
                        },
                    )
            slot_denied = bool(
                row.get("control_mode") == "SUMO_WAIT"
                and _as_bool(row.get("grant_valid"))
                and _as_bool(row.get("reservation_slot_open"))
                and not _as_bool(row.get("inside_conflict_zone"))
                and not _as_bool(row.get("safety_allowed"))
                and not close_leader_blocked
            )
            if slot_denied:
                active_slot_denial_ids.add(vehicle_id)
                denial_count = (
                    self.reservation_slot_denial_steps.get(vehicle_id, 0) + 1
                )
                self.reservation_slot_denial_steps[vehicle_id] = denial_count
                if (
                    denial_count
                    >= self.config.reservation_slot_denial_consecutive_steps
                ):
                    return self._record(
                        "reservation_slot_safety_denial",
                        step,
                        "An open reservation slot remained unsafe for too long.",
                        {
                            **snapshot,
                            "vehicle_id": vehicle_id,
                            "reservation_slot_denial_steps": denial_count,
                            "failed_checks": sorted(failed_checks),
                        },
                    )
            unnecessary = bool(
                row.get("control_mode") == "SUMO_WAIT"
                and row.get("transition_reason") == "g_i_zero"
                and not _as_bool(row.get("grant_valid"))
                and not _as_bool(row.get("inside_conflict_zone"))
                and float(row.get("request_waiting_time", 0.0) or 0.0) > 0.0
                and float(row.get("distance_to_stop_line", float("inf")) or 0.0)
                <= self.config.unnecessary_wait_stopline_distance
                and (
                    not str(row.get("leader_id", ""))
                    or float(row.get("leader_gap", float("inf")) or 0.0) > 12.0
                )
                and _as_bool(row.get("immediate_entry_safe"))
                and failed_checks <= {"grant_invalid"}
                and not non_displaceable_icv_ids
                and not guard_blocked
            )
            if not unnecessary:
                self.unnecessary_wait_steps.pop(vehicle_id, None)
                continue
            active_ids.add(vehicle_id)
            count = self.unnecessary_wait_steps.get(vehicle_id, 0) + 1
            self.unnecessary_wait_steps[vehicle_id] = count
            if count >= self.config.unnecessary_wait_consecutive_steps:
                return self._record(
                    "unnecessary_icv_wait",
                    step,
                    "An ICV remained stopped despite a safe immediate-entry counterfactual.",
                    {
                        **snapshot,
                        "vehicle_id": vehicle_id,
                        "unnecessary_wait_steps": count,
                        "failed_checks": sorted(failed_checks),
                        "immediate_entry_failed_checks": sorted(
                            _json_string_set(
                                row.get("immediate_entry_failed_checks")
                            )
                        ),
                    },
                )
        for vehicle_id in set(self.unnecessary_wait_steps) - active_ids:
            self.unnecessary_wait_steps.pop(vehicle_id, None)
        for vehicle_id in (
            set(self.starvation_clear_gap_steps)
            - active_starvation_clear_gap_ids
        ):
            self.starvation_clear_gap_steps.pop(vehicle_id, None)
        for guard_key in set(self.starvation_guard_block_steps) - active_guard_keys:
            self.starvation_guard_block_steps.pop(guard_key, None)
        for vehicle_id in (
            set(self.reservation_slot_denial_steps) - active_slot_denial_ids
        ):
            self.reservation_slot_denial_steps.pop(vehicle_id, None)
        for vehicle_id in (
            set(self.authorized_stop_steps) - active_authorized_stop_ids
        ):
            self.authorized_stop_steps.pop(vehicle_id, None)
        return None

    def observe_evaluation(
        self,
        *,
        step: int,
        reward: float,
        collision_rate: float,
        deadlock_rate: float,
        snapshot: Mapping[str, Any],
    ) -> FailureEvent | None:
        values = (reward, collision_rate, deadlock_rate)
        if any(not math.isfinite(value) for value in values):
            return self._record("non_finite_metric", step, "Evaluation metric is NaN or Inf.", snapshot)
        self.reward_history.append(reward)
        if collision_rate > 0.0:
            return self._record("collision_rate_nonzero", step, "Collision safety gate failed.", snapshot)
        if deadlock_rate > 0.01:
            return self._record("deadlock_rate_high", step, "Deadlock rate exceeded 1%.", snapshot)
        window = self.config.plateau_evaluation_windows
        if len(self.reward_history) >= window:
            recent = self.reward_history[-window:]
            if max(recent) - min(recent) < self.config.minimum_reward_improvement:
                return self._record("reward_plateau", step, "Reward did not improve over the registered window.", snapshot)
        return None

    def observe_post_episode_safety(
        self,
        *,
        step: int,
        emergency_braking_count: int,
        critical_icv_encounter_count: int = 0,
        geometry_validation_available: bool = True,
        snapshot: Mapping[str, Any],
    ) -> FailureEvent | None:
        if emergency_braking_count < 0 or critical_icv_encounter_count < 0:
            raise ValueError("Post-episode safety counts must be non-negative.")
        if (
            self.config.enforce_absolute_sumo_emergency_braking_gate
            and emergency_braking_count > 0
        ):
            return self._record(
                "sumo_emergency_braking",
                step,
                "SUMO reported emergency braking during the episode.",
                {
                    **snapshot,
                    "emergency_braking_count": emergency_braking_count,
                },
            )
        if not geometry_validation_available:
            return self._record(
                "surrogate_safety_evidence_missing",
                step,
                "Geometry-validated surrogate safety evidence is unavailable.",
                snapshot,
            )
        if (
            self.config.enforce_absolute_icv_surrogate_gate
            and critical_icv_encounter_count > 0
        ):
            return self._record(
                "surrogate_safety_critical_icv_conflict",
                step,
                "A geometry-validated critical encounter involved an ICV.",
                {
                    **snapshot,
                    "critical_icv_encounter_count": critical_icv_encounter_count,
                },
            )
        return None

    def observe_paired_evaluation(
        self,
        *,
        step: int,
        comparison: Mapping[str, Any],
        snapshot: Mapping[str, Any],
    ) -> FailureEvent | None:
        """Fail a training episode that regresses against its exact native pair."""

        route_identity = comparison.get("route_identity", {})
        vehicle_identity = comparison.get("vehicle_manifest_identity", {})
        pair_contract = comparison.get("pair_contract", {})
        contract_passed = bool(
            isinstance(route_identity, Mapping)
            and route_identity.get("passed")
            and isinstance(vehicle_identity, Mapping)
            and vehicle_identity.get("passed")
            and isinstance(pair_contract, Mapping)
            and pair_contract.get("only_control_condition_differs")
        )
        if not contract_passed:
            return self._record(
                "paired_contract_invalid",
                step,
                "Native and controlled episodes do not share an identical demand contract.",
                {**snapshot, "paired_comparison": dict(comparison)},
            )
        gates = comparison.get("supervision_gates", {})
        if not isinstance(gates, Mapping):
            gates = {}
        failed = tuple(sorted(name for name, passed in gates.items() if not passed))
        if not failed:
            return None
        safety_gates = {
            "collision_noninferiority",
            "critical_conflict_noninferiority",
            "emergency_braking_noninferiority",
            "trajectory_emergency_deceleration_noninferiority",
            "teleport_noninferiority",
        }
        code = (
            "paired_safety_regression"
            if safety_gates.intersection(failed)
            else "paired_efficiency_regression"
        )
        return self._record(
            code,
            step,
            "Controlled episode failed its paired native-baseline gates.",
            {
                **snapshot,
                "failed_paired_gates": failed,
                "paired_delta": comparison.get("paired_delta", {}),
                "safety_delta": comparison.get("safety_delta", {}),
                "efficiency_delta": comparison.get("efficiency_delta", {}),
            },
        )

    def register_best_checkpoint(self, checkpoint_ref: str) -> None:
        if not checkpoint_ref:
            raise ValueError("checkpoint_ref must be non-empty.")
        self.best_checkpoint_ref = checkpoint_ref

    def recovery_action(self, event: FailureEvent) -> Mapping[str, str]:
        if self.best_checkpoint_ref is None:
            return {"action": "stop_without_rollback", "reason": event.code}
        return {
            "action": "rollback_registered_best_checkpoint",
            "checkpoint_ref": self.best_checkpoint_ref,
            "reason": event.code,
        }

    def _record(self, code: str, step: int, message: str, snapshot: Mapping[str, Any]) -> FailureEvent:
        event = FailureEvent(code, step, message, dict(snapshot))
        self.failure_events.append(event)
        path = self.output_dir / f"diagnosis_step_{step:08d}.json"
        reward_values, reward_shares = _reward_component_diagnosis(snapshot)
        payload = {
            "failure": asdict(event),
            "abnormal_frame_trajectory": list(
                snapshot.get("abnormal_frame_trajectory", ())
            ),
            "failed_action": snapshot.get("action"),
            "reward_component_values": reward_values,
            "reward_component_absolute_shares": reward_shares,
            "recovery": self.recovery_action(event),
            "policy": "diagnose_rollback_and_registered_episode_boundary_presets_only",
        }
        encoded = json.dumps(payload, indent=2, sort_keys=True)
        path.write_text(encoded, encoding="utf-8")
        (self.output_dir / "diagnosis.json").write_text(encoded, encoding="utf-8")
        return event


class EpisodeBoundaryConfigCatalog:
    """Allows only pre-registered, auditable config changes between episodes."""

    def __init__(self, presets: Mapping[str, Mapping[str, Any]]) -> None:
        self.presets = {name: dict(value) for name, value in presets.items()}

    def select(self, name: str, *, at_episode_boundary: bool) -> Mapping[str, Any]:
        if not at_episode_boundary:
            raise RuntimeError("Configuration changes are only allowed at an episode boundary.")
        if name not in self.presets:
            raise KeyError(f"Unregistered configuration preset: {name}")
        return dict(self.presets[name])


class LoopEnvironment(Protocol):
    def reset(self) -> Mapping[str, Any]:
        ...

    def step(self, action: Any) -> tuple[Mapping[str, Any], float, bool, Mapping[str, Any]]:
        ...


def run_guarded_episode(
    *,
    environment: LoopEnvironment,
    decide: Callable[[Mapping[str, Any]], Any],
    supervisor: TrainingSupervisor,
    maximum_steps: int,
) -> Mapping[str, Any]:
    observation = environment.reset()
    total_reward = 0.0
    recent_frames: list[dict[str, Any]] = []
    for step in range(maximum_steps):
        action = decide(observation)
        observation, reward, done, info = environment.step(action)
        total_reward += float(reward)
        recent_frames.append(
            {
                "step": step,
                "observation": observation,
                "action": repr(action),
                "reward": float(reward),
                "info": dict(info),
            }
        )
        if len(recent_frames) > 32:
            del recent_frames[0]
        event = supervisor.observe_intersection(
            step=step,
            vehicle_speeds=tuple(float(value) for value in info.get("intersection_vehicle_speeds", ())),
            snapshot={
                "observation": observation,
                "action": repr(action),
                "info": dict(info),
                "reward_components": dict(info.get("reward_components", {})),
                "abnormal_frame_trajectory": list(recent_frames),
            },
        )
        if event is not None:
            return {"completed": False, "failure": asdict(event), "total_reward": total_reward, "steps": step + 1}
        if done:
            return {"completed": True, "failure": None, "total_reward": total_reward, "steps": step + 1}
    return {
        "completed": False,
        "failure": {"code": "maximum_steps", "message": "Episode reached the configured limit."},
        "total_reward": total_reward,
        "steps": maximum_steps,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _json_string_set(value: Any) -> set[str]:
    if value in (None, ""):
        return set()
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [item for item in value.split() if item]
    if isinstance(value, (list, tuple, set)):
        return {str(item) for item in value}
    return {str(value)}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _reward_component_diagnosis(
    snapshot: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    info = snapshot.get("info")
    latest = snapshot.get("latest_summary")
    candidates = [
        snapshot.get("reward_components"),
        info.get("reward_components") if isinstance(info, Mapping) else None,
        latest.get("reward_components") if isinstance(latest, Mapping) else None,
    ]
    source = next((item for item in candidates if isinstance(item, Mapping)), {})
    values: dict[str, float] = {}
    for key, value in source.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            values[str(key)] = number
    magnitude = sum(abs(value) for value in values.values())
    shares = {
        key: (abs(value) / magnitude if magnitude > 0.0 else 0.0)
        for key, value in values.items()
    }
    return values, shares
