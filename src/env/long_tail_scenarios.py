from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


LONG_TAIL_EVENT_CODES = {
    "low_friction": "LOW_FRICTION_WEATHER",
    "conflict_obstacle": "CONFLICT_ZONE_OBSTACLE",
    "emergency_vehicle": "EMERGENCY_VEHICLE_PRIORITY",
}


@dataclass(frozen=True)
class LongTailScenarioConfig:
    kind: str
    event_start_seconds: float = 5.0
    obstacle_duration_seconds: float = 8.0
    low_friction_acceleration: float = 1.5
    low_friction_deceleration: float = 2.5
    low_friction_emergency_deceleration: float = 4.0

    def __post_init__(self) -> None:
        if self.kind not in LONG_TAIL_EVENT_CODES:
            raise ValueError(f"Unknown long-tail scenario: {self.kind}")
        if self.event_start_seconds < 0.0 or self.obstacle_duration_seconds <= 0.0:
            raise ValueError("Long-tail event timing is invalid.")
        if min(
            self.low_friction_acceleration,
            self.low_friction_deceleration,
            self.low_friction_emergency_deceleration,
        ) <= 0.0:
            raise ValueError("Low-friction dynamics must be positive.")


class LongTailScenarioHook:
    """Apply reviewed SUMO long-tail events without bypassing controller authority."""

    def __init__(self, config: LongTailScenarioConfig) -> None:
        self.config = config
        self.reset()

    @property
    def event_codes(self) -> tuple[str, ...]:
        return (LONG_TAIL_EVENT_CODES[self.config.kind],)

    def reset(self) -> None:
        self.started = False
        self.affected_vehicle_ids: set[str] = set()
        self.obstacle_vehicle_id: str | None = None
        self.obstacle_started_at: float | None = None
        self.obstacle_released = False
        self.emergency_vehicle_id: str | None = None
        self.sumo_command_error_count = 0

    def on_start(self, *, libsumo: Any, controller: Any, config: Any) -> None:
        del libsumo, config
        self.reset()
        controller.emergency_vehicle_ids.clear()

    def before_observe(
        self,
        *,
        libsumo: Any,
        simulation_time: float,
        states: Sequence[Any],
        controller: Any,
    ) -> None:
        if simulation_time + 1e-9 < self.config.event_start_seconds:
            return
        self.started = True
        if self.config.kind == "low_friction":
            self._apply_low_friction(libsumo, states)
        elif self.config.kind == "conflict_obstacle":
            self._apply_conflict_obstacle(libsumo, simulation_time, states)
        else:
            self._apply_emergency_priority(libsumo, states, controller)

    def _apply_low_friction(self, libsumo: Any, states: Sequence[Any]) -> None:
        for state in states:
            if state.vehicle_id in self.affected_vehicle_ids:
                continue
            try:
                libsumo.vehicle.setAccel(
                    state.vehicle_id, self.config.low_friction_acceleration
                )
                libsumo.vehicle.setDecel(
                    state.vehicle_id, self.config.low_friction_deceleration
                )
                libsumo.vehicle.setEmergencyDecel(
                    state.vehicle_id,
                    self.config.low_friction_emergency_deceleration,
                )
                self.affected_vehicle_ids.add(state.vehicle_id)
            except Exception:
                self.sumo_command_error_count += 1

    def _apply_conflict_obstacle(
        self, libsumo: Any, simulation_time: float, states: Sequence[Any]
    ) -> None:
        if self.obstacle_vehicle_id is None:
            candidates = [
                state
                for state in states
                if state.vehicle_type == "HDV" and state.inside_target_junction
            ]
            if candidates:
                chosen = sorted(candidates, key=lambda state: state.vehicle_id)[0]
                self.obstacle_vehicle_id = chosen.vehicle_id
                self.obstacle_started_at = simulation_time
                try:
                    libsumo.vehicle.setColor(chosen.vehicle_id, (25, 25, 25, 255))
                except Exception:
                    self.sumo_command_error_count += 1
        if self.obstacle_vehicle_id is None or self.obstacle_started_at is None:
            return
        if self.obstacle_vehicle_id not in {
            state.vehicle_id for state in states
        }:
            self.obstacle_released = True
            return
        elapsed = simulation_time - self.obstacle_started_at
        try:
            if elapsed < self.config.obstacle_duration_seconds:
                libsumo.vehicle.setSpeed(self.obstacle_vehicle_id, 0.0)
                self.affected_vehicle_ids.add(self.obstacle_vehicle_id)
            elif not self.obstacle_released:
                libsumo.vehicle.setSpeed(self.obstacle_vehicle_id, -1.0)
                self.obstacle_released = True
        except Exception:
            self.sumo_command_error_count += 1

    def _apply_emergency_priority(
        self, libsumo: Any, states: Sequence[Any], controller: Any
    ) -> None:
        if self.emergency_vehicle_id is None:
            candidates = [
                state
                for state in states
                if state.vehicle_type == "HDV"
                and not state.inside_target_junction
                and not state.edge_id.startswith(":")
            ]
            if not candidates:
                return
            chosen = min(candidates, key=lambda state: (state.time_loss, state.vehicle_id))
            self.emergency_vehicle_id = chosen.vehicle_id
            try:
                libsumo.vehicle.setColor(chosen.vehicle_id, (245, 210, 35, 255))
            except Exception:
                self.sumo_command_error_count += 1
        controller.emergency_vehicle_ids.add(self.emergency_vehicle_id)
        self.affected_vehicle_ids.add(self.emergency_vehicle_id)

    def audit(self) -> dict[str, Any]:
        activated = bool(
            self.started
            and (
                self.affected_vehicle_ids
                or self.obstacle_vehicle_id
                or self.emergency_vehicle_id
            )
        )
        return {
            "schema_version": "sumo_long_tail_scenario_audit_v1",
            "kind": self.config.kind,
            "event_codes": list(self.event_codes),
            "event_started": self.started,
            "event_activated": activated,
            "affected_vehicle_count": len(self.affected_vehicle_ids),
            "obstacle_vehicle_id": self.obstacle_vehicle_id,
            "obstacle_duration_seconds": self.config.obstacle_duration_seconds,
            "obstacle_released": self.obstacle_released,
            "emergency_vehicle_id": self.emergency_vehicle_id,
            "sumo_command_error_count": self.sumo_command_error_count,
        }

    def structured_observations(self) -> dict[str, Any]:
        if not self.started or not self._observable_event_active():
            return {"scene_change_active": False, "event_trigger_codes": ()}
        common: dict[str, Any] = {
            "scene_change_active": True,
            "event_trigger_codes": ("UNCLASSIFIED_SCENE_CHANGE",),
        }
        if self.config.kind == "low_friction":
            return {
                **common,
                "road_surface": {
                    "vehicle_acceleration_limit_mps2": self.config.low_friction_acceleration,
                    "vehicle_deceleration_limit_mps2": self.config.low_friction_deceleration,
                    "vehicle_emergency_deceleration_limit_mps2": self.config.low_friction_emergency_deceleration,
                },
            }
        if self.config.kind == "conflict_obstacle":
            return {
                **common,
                "stationary_conflict_zone_vehicle": {
                    "present": self.obstacle_vehicle_id is not None
                    and not self.obstacle_released,
                    "vehicle_id": self.obstacle_vehicle_id,
                    "planned_observation_seconds": self.config.obstacle_duration_seconds,
                },
            }
        return {
            **common,
            "priority_vehicle": {
                "present": self.emergency_vehicle_id is not None,
                "vehicle_id": self.emergency_vehicle_id,
                "vehicle_class": "ambulance_or_emergency_response",
                "statutory_priority_required": True,
            },
        }

    def _observable_event_active(self) -> bool:
        if self.config.kind == "low_friction":
            return bool(self.affected_vehicle_ids)
        if self.config.kind == "conflict_obstacle":
            return self.obstacle_vehicle_id is not None and not self.obstacle_released
        return self.emergency_vehicle_id is not None
