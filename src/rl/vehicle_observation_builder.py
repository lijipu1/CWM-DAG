from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.rl.downstream_features import compute_downstream_features
from src.rl.online_risk_features import compute_online_risk_features
from src.rl.online_vehicle_observation import APPROACHES, CONTROL_MODES, MOTION_ACTIONS, MOVEMENTS, TACTICAL_ACTIONS, OnlineVehicleObservation, make_online_observation


@dataclass
class VehicleObservationBuilder:
    movement_map: dict[str, Any]
    conflict_matrix: dict[str, Any]
    control_zone_distance: float = 50.0
    downstream_min_space: float = 8.0
    downstream_projection_seconds: float = 1.0
    previous_tactical: dict[str, str] = field(default_factory=dict)
    previous_motion: dict[str, str] = field(default_factory=dict)

    def build_from_current_state(
        self,
        *,
        ego: dict[str, Any],
        current_states: list[dict[str, Any]],
        control_row: dict[str, Any],
        phase_row: dict[str, Any] | None,
        leader: dict[str, Any] | None = None,
        simulation_time: float,
    ) -> OnlineVehicleObservation:
        values: dict[str, float | None] = {}
        missing: dict[str, str] = {}
        movement_id = str(ego.get("movement_id") or control_row.get("movement_id") or "")
        approach = str(ego.get("approach") or (movement_id[:1] if movement_id else ""))
        turn = str(ego.get("turn") or (movement_id[2:3] if len(movement_id) >= 3 else ""))
        inside = _bool(ego.get("inside_target_junction") or control_row.get("inside_conflict_zone"))
        lane_position = _float(ego.get("lane_position"), 0.0)
        measured_distance = _float(ego.get("distance_to_stop_line"), None)
        distance_to_stop = (
            0.0
            if inside
            else measured_distance
            if measured_distance is not None
            else max(0.0, self.control_zone_distance - lane_position)
        )
        distance_to_exit = max(0.0, 50.0 - lane_position) if inside else distance_to_stop + 50.0
        values.update(
            {
                "speed": _float(ego.get("speed"), None),
                "acceleration": _float(ego.get("acceleration"), None),
                "distance_to_stop_line": distance_to_stop,
                "distance_to_conflict_zone": 0.0 if inside else distance_to_stop,
                "distance_to_exit": distance_to_exit,
                "inside_conflict_zone": float(inside),
                "movement_id_code": float(MOVEMENTS.index(movement_id)) if movement_id in MOVEMENTS else None,
                "approach_code": float(APPROACHES.index(approach)) if approach in APPROACHES else None,
                "turn_code": float(TURNS.index(turn)) if turn in TURNS else None,
            }
        )
        if leader and leader.get("leader_id"):
            leader_speed = _float(leader.get("leader_speed"), None)
            speed = _float(ego.get("speed"), 0.0)
            values.update(
                {
                    "leader_exists": 1.0,
                    "leader_gap": _float(leader.get("leader_gap"), None),
                    "leader_speed": leader_speed,
                    "relative_speed": None if leader_speed is None else speed - leader_speed,
                }
            )
        else:
            values.update({"leader_exists": 0.0, "leader_gap": None, "leader_speed": None, "relative_speed": None})
            missing.update({"leader_gap": "no_leader", "leader_speed": "no_leader", "relative_speed": "no_leader"})
        grant_valid = _bool(control_row.get("grant_valid"))
        grant_id = str(control_row.get("grant_id", ""))
        values["grant_valid"] = float(grant_valid)
        values["grant_remaining_time"] = _float(control_row.get("grant_remaining_time"), None)
        values["grant_age"] = _float(control_row.get("grant_age"), None)
        if grant_valid and grant_id and values["grant_remaining_time"] is None:
            values["grant_remaining_time"] = 1.0
        if grant_valid and grant_id and values["grant_age"] is None:
            values["grant_age"] = 0.0
        if not grant_valid:
            missing.update({"grant_remaining_time": "no_valid_grant", "grant_age": "no_valid_grant"})
        values["current_phase_age"] = _float((phase_row or {}).get("current_phase_age"), 0.0)
        risk = compute_online_risk_features(
            ego={**ego, "movement_id": movement_id},
            current_states=current_states,
            conflict_matrix=self.conflict_matrix,
            control_zone_distance=self.control_zone_distance,
        )
        values.update(
            {
                "conflict_zone_occupancy": float(risk.conflict_zone_occupancy),
                "nearest_conflicting_vehicle_exists": float(risk.nearest_conflicting_vehicle_exists),
                "nearest_conflicting_vehicle_distance": risk.nearest_conflicting_vehicle_distance,
                "nearest_conflicting_vehicle_speed": risk.nearest_conflicting_vehicle_speed,
                "predicted_ttc": risk.predicted_ttc,
                "predicted_pet": risk.predicted_pet,
            }
        )
        if not risk.nearest_conflicting_vehicle_exists:
            for name in ("nearest_conflicting_vehicle_distance", "nearest_conflicting_vehicle_speed", "predicted_ttc", "predicted_pet"):
                missing[name] = "no_conflicting_vehicle"
        downstream = compute_downstream_features(
            ego={**ego, "movement_id": movement_id},
            current_states=current_states,
            movement_map=self.movement_map,
            minimum_space=self.downstream_min_space,
            projection_seconds=self.downstream_projection_seconds,
        )
        values.update(
            {
                "downstream_available": None if downstream.downstream_available is None else float(downstream.downstream_available),
                "downstream_space": downstream.downstream_space,
                "downstream_vehicle_count": None if downstream.downstream_vehicle_count is None else float(downstream.downstream_vehicle_count),
                "nearest_downstream_vehicle_gap": downstream.nearest_downstream_vehicle_gap,
            }
        )
        if not downstream.validity:
            for name in ("downstream_available", "downstream_space", "downstream_vehicle_count", "nearest_downstream_vehicle_gap"):
                missing[name] = downstream.missing_reason
        elif downstream.nearest_downstream_vehicle_gap is None:
            missing["nearest_downstream_vehicle_gap"] = "not_applicable"
        mode = str(control_row.get("control_mode", ""))
        prev_tactical = self.previous_tactical.get(str(ego.get("vehicle_id", "")), "")
        prev_motion = self.previous_motion.get(str(ego.get("vehicle_id", "")), "")
        values["current_control_mode_code"] = float(CONTROL_MODES.index(mode)) if mode in CONTROL_MODES else None
        values["previous_tactical_action_code"] = float(TACTICAL_ACTIONS.index(prev_tactical)) if prev_tactical in TACTICAL_ACTIONS else None
        values["previous_motion_action_code"] = float(MOTION_ACTIONS.index(prev_motion)) if prev_motion in MOTION_ACTIONS else None
        if not prev_tactical:
            missing["previous_tactical_action_code"] = "not_applicable"
        if not prev_motion:
            missing["previous_motion_action_code"] = "not_applicable"
        observation = make_online_observation(
            values,
            missing,
            {
                "observation_timestamp": simulation_time,
                "built_before_action": True,
                "data_source": "libsumo_current_state" if ego.get("source") == "libsumo" else "current_state_trace",
                "leader_id": (leader or {}).get("leader_id") or None,
                "risk_feature_trace": risk.__dict__,
                "downstream_feature_trace": downstream.__dict__,
            },
        )
        vehicle_id = str(ego.get("vehicle_id", ""))
        if control_row.get("tactical_action"):
            self.previous_tactical[vehicle_id] = str(control_row.get("tactical_action"))
        if control_row.get("motion_action"):
            self.previous_motion[vehicle_id] = str(control_row.get("motion_action"))
        return observation


TURNS = ("L", "S", "R")


def _float(value: Any, default: float | None) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}
