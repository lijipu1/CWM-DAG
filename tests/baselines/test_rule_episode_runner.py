from __future__ import annotations

from types import SimpleNamespace

from src.baselines.rule_episode_runner import (
    _control_relevant_emergency_braking_credit_events,
    _actual_icv_control_start_times,
    _demand_generation_audit,
    _spawn_boundary_audit,
    _sumo_emergency_braking_audit,
)


def test_actual_icv_control_start_ignores_native_only_execution() -> None:
    starts = _actual_icv_control_start_times(
        [
            {
                "simulation_time": 1.0,
                "vehicle_id": "controlled",
                "vehicle_type": "ICV",
                "control_mode": "SUMO_NATIVE",
            },
            {
                "simulation_time": 1.2,
                "vehicle_id": "native_only",
                "vehicle_type": "ICV",
                "control_mode": "SUMO_NATIVE",
            },
            {
                "simulation_time": 1.4,
                "vehicle_id": "controlled",
                "vehicle_type": "ICV",
                "control_mode": "SUMO_WAIT",
            },
            {
                "simulation_time": 1.6,
                "vehicle_id": "hdv",
                "vehicle_type": "HDV",
                "control_mode": "RULE_ENTER",
            },
        ]
    )

    assert starts == {"controlled": 1.4}


def test_sparse_demand_audit_uses_count_aware_statistical_envelope() -> None:
    sparse = SimpleNamespace(
        target_vehicles_per_hour=400.0,
        demand_seconds=100.0,
        raw={"route_generation": {}},
    )
    audit = _demand_generation_audit(sparse, {"vehicle_count": 7})
    assert audit["severity"] == "ok"
    assert audit["small_sample_statistical_tolerance"] is True

    missing = _demand_generation_audit(sparse, {"vehicle_count": 0})
    assert missing["severity"] == "error"

    formal = SimpleNamespace(
        target_vehicles_per_hour=400.0,
        demand_seconds=3600.0,
        raw={"route_generation": {}},
    )
    deviation = _demand_generation_audit(formal, {"vehicle_count": 320})
    assert deviation["accepted_ratio_bounds"] == [0.85, 1.15]
    assert deviation["severity"] == "error"


class _Registry:
    def __init__(self) -> None:
        self.vehicles = {
            "hdv_background": SimpleNamespace(
                vehicle_type="HDV", movement_id="S_L"
            ),
            "hdv_conflict": SimpleNamespace(
                vehicle_type="HDV", movement_id="S_L"
            ),
            "icv_braking": SimpleNamespace(
                vehicle_type="ICV", movement_id="W_L"
            ),
        }

    def vehicle(self, vehicle_id: str):
        return self.vehicles.get(vehicle_id)


def test_unobserved_future_departures_are_not_spawn_boundary_violations() -> None:
    audit = _spawn_boundary_audit(
        {
            "vehicle_count": 3,
            "movement_counts": {"E_S": 3},
            "upstream_route_extension": {
                "E_S": {"distance_to_stop_line_at_departure": 65.0}
            },
        },
        control_zone_distance=50.0,
        observed_spawn_distances={"departed": 65.0},
    )

    assert audit["missing_observation_count"] == 2
    assert not audit["observation_coverage_complete"]
    assert audit["violation_count"] == 0
    assert audit["all_vehicles_spawn_outside_control_zone"]


def test_emergency_braking_audit_separates_background_and_controlled_events(
    tmp_path,
) -> None:
    (tmp_path / "sumo_stderr.log").write_text(
        "\n".join(
            [
                "Warning: Vehicle 'hdv_background' performs emergency braking "
                "on lane '-54_3' with decel=9.00, wished=4.20, "
                "severity=1.00, time=10.00.",
                "Warning: Vehicle 'hdv_conflict' performs emergency braking "
                "on lane ':82_7_0' with decel=9.00, wished=4.20, "
                "severity=1.00, time=20.00.",
                "Warning: Vehicle 'icv_braking' performs emergency braking "
                "on lane ':82_17_0' with decel=9.00, wished=4.20, "
                "severity=1.00, time=30.00.",
            ]
        ),
        encoding="utf-8",
    )
    audit = _sumo_emergency_braking_audit(
        output_dir=tmp_path,
        registry=_Registry(),
        control_rows=[
            {
                "simulation_time": 20.0,
                "vehicle_id": "icv_inside",
                "movement_id": "W_L",
                "inside_conflict_zone": True,
            }
        ],
        conflict_matrix={
            "matrix": {"S_L": {"W_L": {"conflict": True}}}
        },
    )

    assert audit["event_count"] == 3
    assert audit["controlled_emergency_braking_count"] == 2
    assert audit["background_emergency_braking_count"] == 1
    assert audit["events"][0]["attribution_reason"] == (
        "native_background_without_conflicting_icv"
    )
    assert audit["events"][1]["conflicting_icv_ids"] == ["icv_inside"]
    assert audit["events"][2]["attribution_reason"] == (
        "controlled_icv_emergency_braking"
    )


def test_emergency_braking_audit_uses_live_st_graph_conflict_interval(
    tmp_path,
) -> None:
    (tmp_path / "sumo_stderr.log").write_text(
        "Warning: Vehicle 'hdv_conflict' performs emergency braking "
        "on lane '-54_3' with decel=9.00, wished=4.20, "
        "severity=1.00, time=20.40.",
        encoding="utf-8",
    )
    control_rows = [
        {
            "simulation_time": 20.4,
            "vehicle_id": "icv_inside",
            "movement_id": "W_L",
            "inside_conflict_zone": True,
        }
    ]
    cleared_audit = _sumo_emergency_braking_audit(
        output_dir=tmp_path,
        registry=_Registry(),
        control_rows=control_rows,
        joint_plan_rows=[
            {
                "simulation_time": 20.4,
                "fixed_occupancy_contracts": "[]",
            }
        ],
        conflict_matrix={"matrix": {"S_L": {"W_L": {"conflict": True}}}},
    )

    event = cleared_audit["events"][0]
    assert not event["controlled_attribution"]
    assert event["coarse_conflicting_icv_ids"] == ["icv_inside"]
    assert event["conflicting_icv_ids"] == []
    assert event["attribution_reason"] == (
        "icv_cleared_pair_conflict_before_braking"
    )

    active_audit = _sumo_emergency_braking_audit(
        output_dir=tmp_path,
        registry=_Registry(),
        control_rows=control_rows,
        joint_plan_rows=[
            {
                "simulation_time": 20.4,
                "fixed_occupancy_contracts": (
                    '[{"vehicle_id":"icv_inside","entry_time":20.0,'
                    '"exit_time":20.8}]'
                ),
            }
        ],
        conflict_matrix={"matrix": {"S_L": {"W_L": {"conflict": True}}}},
    )

    assert active_audit["events"][0]["controlled_attribution"]
    assert active_audit["events"][0]["conflicting_icv_ids"] == ["icv_inside"]


def test_emergency_braking_credit_accepts_transaction_or_live_conflict() -> None:
    audit = {
        "events": [
            {
                "vehicle_id": "hdv",
                "vehicle_type": "HDV",
                "simulation_time": 20.4,
                "controlled_attribution": True,
                "transactional_occupancy_evidence_available": True,
                "conflicting_icv_ids": ["icv_inside"],
                "attribution_reason": "active_icv_conflict_point_occupancy",
            },
            {
                "vehicle_id": "hdv_coarse",
                "vehicle_type": "HDV",
                "simulation_time": 30.0,
                "controlled_attribution": True,
                "transactional_occupancy_evidence_available": False,
                "conflicting_icv_ids": ["icv_coarse"],
                "attribution_reason": "active_icv_conflict_point_occupancy",
            },
            {
                "vehicle_id": "hdv_cleared",
                "vehicle_type": "HDV",
                "simulation_time": 40.0,
                "controlled_attribution": False,
                "transactional_occupancy_evidence_available": True,
                "conflicting_icv_ids": [],
                "attribution_reason": "icv_cleared_pair_conflict_before_braking",
            },
        ]
    }

    assert _control_relevant_emergency_braking_credit_events(audit) == (
        {
            "classification": "control_relevant",
            "source": "sumo_emergency_braking",
            "measure": "emergency_braking",
            "measure_time": 20.4,
            "icv_ids": ["icv_inside"],
            "cost_field": "hdv_disturbance",
            "attribution_reason": "active_icv_conflict_point_occupancy",
        },
        {
            "classification": "control_relevant",
            "source": "sumo_emergency_braking",
            "measure": "emergency_braking",
            "measure_time": 30.0,
            "icv_ids": ["icv_coarse"],
            "cost_field": "hdv_disturbance",
            "attribution_reason": "active_icv_conflict_point_occupancy",
        },
    )
