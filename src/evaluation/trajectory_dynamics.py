from __future__ import annotations

import math
from typing import Any, Iterable, Mapping


HARSH_BRAKING_THRESHOLD_MPS2 = -3.0
EMERGENCY_DECELERATION_THRESHOLD_MPS2 = -4.5
# SUMO reports longitudinal acceleration at a finite precision.  A paired
# comparison must not classify -4.413 m/s2 in the native run and -4.500 m/s2
# in the controlled run as different safety events solely because one sample
# falls just above the nominal threshold.  Keep the legal/comfort threshold
# unchanged and apply this measurement tolerance only to event classification.
EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2 = 0.1
HIGH_JERK_THRESHOLD_MPS3 = 4.0


def trajectory_dynamics_metrics(
    rows: Iterable[Mapping[str, Any]],
    begin_time: float,
    end_time: float,
) -> dict[str, int | float]:
    """Summarize event-based trajectory comfort metrics by vehicle class."""
    if not math.isfinite(begin_time) or not math.isfinite(end_time):
        raise ValueError("Trajectory dynamics window must be finite.")
    if end_time <= begin_time:
        raise ValueError("Trajectory dynamics window must have positive duration.")

    by_vehicle: dict[str, dict[str, Any]] = {}
    for row in rows:
        simulation_time = _number(row.get("simulation_time"))
        if not begin_time <= simulation_time < end_time:
            continue
        vehicle_id = str(row.get("vehicle_id", "")).strip()
        if not vehicle_id:
            continue
        record = by_vehicle.setdefault(
            vehicle_id,
            {
                "vehicle_type": str(row.get("vehicle_type", "UNKNOWN")).upper(),
                "samples": [],
            },
        )
        record["samples"].append(
            (simulation_time, _number(row.get("acceleration")))
        )

    grouped: dict[str, dict[str, int | float]] = {
        "all": _empty_metrics(),
        "icv": _empty_metrics(),
        "hdv": _empty_metrics(),
    }
    for record in by_vehicle.values():
        metrics = _vehicle_metrics(record["samples"])
        _merge_metrics(grouped["all"], metrics)
        vehicle_type = str(record["vehicle_type"]).lower()
        if vehicle_type in ("icv", "hdv"):
            _merge_metrics(grouped[vehicle_type], metrics)

    result = dict(grouped["all"])
    for vehicle_type in ("icv", "hdv"):
        for key, value in grouped[vehicle_type].items():
            result[f"{vehicle_type}_{key}"] = value
    return result


def trajectory_emergency_deceleration_events(
    rows: Iterable[Mapping[str, Any]],
    begin_time: float,
    end_time: float,
    *,
    vehicle_type: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Return threshold-crossing events with vehicle identity for RL credit."""

    expected_type = str(vehicle_type).upper() if vehicle_type is not None else None
    samples: list[tuple[float, str, str, float]] = []
    for row in rows:
        simulation_time = _number(row.get("simulation_time"))
        if not begin_time <= simulation_time < end_time:
            continue
        vehicle_id = str(row.get("vehicle_id", "")).strip()
        observed_type = str(row.get("vehicle_type", "UNKNOWN")).upper()
        if not vehicle_id or (
            expected_type is not None and observed_type != expected_type
        ):
            continue
        samples.append(
            (
                simulation_time,
                vehicle_id,
                observed_type,
                _number(row.get("acceleration")),
            )
        )
    active_by_vehicle: dict[str, bool] = {}
    events: list[dict[str, Any]] = []
    for simulation_time, vehicle_id, observed_type, acceleration in sorted(samples):
        active = acceleration <= (
            EMERGENCY_DECELERATION_THRESHOLD_MPS2
            + EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2
        )
        if active and not active_by_vehicle.get(vehicle_id, False):
            events.append(
                {
                    "classification": "control_relevant",
                    "source": "trajectory_dynamics",
                    "measure": "trajectory_emergency_deceleration",
                    "measure_time": simulation_time,
                    "vehicle_id": vehicle_id,
                    "vehicle_type": observed_type,
                    "icv_ids": [vehicle_id] if observed_type == "ICV" else [],
                    "acceleration_mps2": acceleration,
                }
            )
        active_by_vehicle[vehicle_id] = active
    return tuple(events)


def _empty_metrics() -> dict[str, int | float]:
    return {
        "observed_vehicle_count": 0,
        "harsh_braking_event_count": 0,
        "emergency_deceleration_event_count": 0,
        "high_jerk_sample_count": 0,
        "minimum_acceleration_mps2": 0.0,
    }


def _vehicle_metrics(samples: list[tuple[float, float]]) -> dict[str, int | float]:
    samples.sort()
    harsh_braking = 0
    emergency_deceleration = 0
    high_jerk = 0
    minimum_acceleration = 0.0
    previous_acceleration: float | None = None
    previous_time: float | None = None
    harsh_active = False
    emergency_active = False
    for simulation_time, acceleration in samples:
        minimum_acceleration = min(minimum_acceleration, acceleration)
        if acceleration <= HARSH_BRAKING_THRESHOLD_MPS2 and not harsh_active:
            harsh_braking += 1
        if (
            acceleration
            <= EMERGENCY_DECELERATION_THRESHOLD_MPS2
            + EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2
            and not emergency_active
        ):
            emergency_deceleration += 1
        harsh_active = acceleration <= HARSH_BRAKING_THRESHOLD_MPS2
        # Keep the hysteresis state on the same measurement-tolerant boundary
        # used for event entry.  Using the nominal threshold here would split
        # one contiguous SUMO-reported braking episode into repeated events
        # whenever acceleration rounds to a value between -4.5 and -4.4 m/s2.
        emergency_active = acceleration <= (
            EMERGENCY_DECELERATION_THRESHOLD_MPS2
            + EMERGENCY_DECELERATION_MEASUREMENT_TOLERANCE_MPS2
        )
        if previous_acceleration is not None and previous_time is not None:
            delta_time = simulation_time - previous_time
            if delta_time > 1.0e-9:
                jerk = abs(acceleration - previous_acceleration) / delta_time
                high_jerk += int(jerk > HIGH_JERK_THRESHOLD_MPS3)
        previous_acceleration = acceleration
        previous_time = simulation_time
    return {
        "observed_vehicle_count": int(bool(samples)),
        "harsh_braking_event_count": harsh_braking,
        "emergency_deceleration_event_count": emergency_deceleration,
        "high_jerk_sample_count": high_jerk,
        "minimum_acceleration_mps2": minimum_acceleration,
    }


def _merge_metrics(
    target: dict[str, int | float], source: Mapping[str, int | float]
) -> None:
    for key in (
        "observed_vehicle_count",
        "harsh_braking_event_count",
        "emergency_deceleration_event_count",
        "high_jerk_sample_count",
    ):
        target[key] = int(target[key]) + int(source[key])
    target["minimum_acceleration_mps2"] = min(
        float(target["minimum_acceleration_mps2"]),
        float(source["minimum_acceleration_mps2"]),
    )


def _number(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0
