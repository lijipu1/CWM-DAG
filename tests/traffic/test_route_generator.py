import copy
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from src.traffic.config import MOVEMENT_IDS, TrafficConfig, load_traffic_config
from src.traffic.route_generator import (
    build_movement_route_plans,
    generate_routes,
    generate_weibull_depart_times,
    group_depart_times_into_platoons,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments" / "debug_medium_50_seed7.yaml"
MOVEMENT_MAP_PATH = PROJECT_ROOT / "data" / "metadata" / "movement_map.json"


def test_movement_probabilities_sum_to_one() -> None:
    config = load_traffic_config(CONFIG_PATH, PROJECT_ROOT)

    assert abs(sum(config.movement_probabilities.values()) - 1.0) < 1e-9


def test_weibull_depart_times_monotonic() -> None:
    times = generate_weibull_depart_times(
        rng=np.random.default_rng(7),
        vehicles_per_hour=720,
        weibull_shape=1.6,
        horizon_seconds=200,
    )

    assert times
    assert times == sorted(times)
    assert len(set(times)) == len(times)


def test_curriculum_platoon_departures_are_grouped_without_changing_count() -> None:
    source = [1.0, 3.0, 8.0, 10.0, 20.0, 21.0]

    grouped = group_depart_times_into_platoons(
        source,
        platoon_size=3,
        intra_platoon_headway=0.2,
        horizon_seconds=30.0,
    )

    assert grouped == [1.0, 1.2, 1.4, 10.0, 10.2, 10.4]
    assert len(grouped) == len(source)


def test_movement_departure_offsets_can_align_control_zone_arrivals() -> None:
    config = _test_config(seed=7, name="movement_offsets")
    config.raw["route_generation"] = {
        "departure_platoon_size": 2,
        "intra_platoon_headway_seconds": 0.0,
        "movement_cycle": ["E_S", "W_S"],
        "departure_offset_by_movement": {"W_S": 6.0},
        "maximum_vehicle_count": 2,
    }

    summary = generate_routes(config)
    by_movement = {row["movement_id"]: row for row in summary["vehicles"]}

    assert math.isclose(
        by_movement["W_S"]["depart"] - by_movement["E_S"]["depart"],
        6.0,
        abs_tol=1e-9,
    )
    assert [row["depart"] for row in summary["vehicles"]] == sorted(
        row["depart"] for row in summary["vehicles"]
    )


def test_same_seed_same_routes() -> None:
    config_a = _test_config(seed=7, name="same_a")
    config_b = _test_config(seed=7, name="same_b")

    generate_routes(config_a)
    generate_routes(config_b)

    assert config_a.path("route_file").read_text(encoding="utf-8") == config_b.path(
        "route_file"
    ).read_text(encoding="utf-8")


def test_different_seed_different_routes() -> None:
    config_a = _test_config(seed=7, name="diff_a")
    config_b = _test_config(seed=8, name="diff_b")

    generate_routes(config_a)
    generate_routes(config_b)

    assert config_a.path("route_file").read_text(encoding="utf-8") != config_b.path(
        "route_file"
    ).read_text(encoding="utf-8")


def test_route_generation_seed_varies_demand_without_changing_audit_seed() -> None:
    config_a = _test_config(seed=7, name="route_rng_a")
    config_b = _test_config(seed=7, name="route_rng_b")
    config_a.raw["route_generation"] = {"random_seed": 101}
    config_b.raw["route_generation"] = {"random_seed": 202}

    summary_a = generate_routes(config_a)
    summary_b = generate_routes(config_b)

    assert summary_a["seed"] == summary_b["seed"] == 7
    assert summary_a["route_generation_seed"] == 101
    assert summary_b["route_generation_seed"] == 202
    assert config_a.path("route_file").read_text(encoding="utf-8") != config_b.path(
        "route_file"
    ).read_text(encoding="utf-8")


def test_actual_icv_penetration_reasonable() -> None:
    summary = generate_routes(_test_config(seed=7, name="penetration"))

    assert summary["vehicle_count"] > 0
    assert 0.30 <= summary["actual_icv_penetration"] <= 0.70
    assert summary["icv_count"] + summary["hdv_count"] == summary["vehicle_count"]


def test_all_vehicles_use_verified_routes() -> None:
    config = _test_config(seed=7, name="verified")
    summary = generate_routes(config)
    movement_map = {
        movement["movement"]: movement
        for movement in json.loads(MOVEMENT_MAP_PATH.read_text(encoding="utf-8"))["movements"]
    }
    root = ET.parse(config.path("route_file")).getroot()
    routes = {route.get("id"): route.get("edges", "").split() for route in root.findall("route")}

    for vehicle in root.findall("vehicle"):
        movement_id = _param(vehicle, "movement_id")
        assert movement_map[movement_id]["connectivity_verified"]
        assert routes[vehicle.get("route")] == movement_map[movement_id]["route_edges"]
    assert len(root.findall("vehicle")) == summary["vehicle_count"]
    assert root.findall("flow") == []


def test_all_12_movements_can_be_sampled() -> None:
    config = _test_config(seed=123, name="all_movements", vehicles_per_hour=7200, horizon=600)
    summary = generate_routes(config)

    assert all(summary["movement_counts"][movement] > 0 for movement in MOVEMENT_IDS)


def test_route_file_is_valid_xml() -> None:
    config = _test_config(seed=7, name="valid_xml")
    generate_routes(config)
    root = ET.parse(config.path("route_file")).getroot()

    assert root.tag == "routes"
    assert {vtype.get("id") for vtype in root.findall("vType")} == {"ICV", "HDV"}
    assert len(root.findall("route")) == 12
    assert root.findall("flow") == []


def test_upstream_routes_spawn_outside_fifty_meter_control_zone() -> None:
    config = _test_config(seed=7, name="upstream_spawn")
    config.raw["route_generation"] = {
        "extend_routes_upstream": True,
        "spawn_distance_to_stop_line": 65.0,
        "depart_speed_by_type": {"ICV": "max", "HDV": "max"},
    }
    movement_map = json.loads(MOVEMENT_MAP_PATH.read_text(encoding="utf-8"))
    plans = build_movement_route_plans(config, movement_map)

    assert set(plans) == set(MOVEMENT_IDS)
    assert all(plan.distance_to_stop_line_at_departure == 65.0 for plan in plans.values())
    assert all(len(plan.route_edges) > 2 for plan in plans.values())

    summary = generate_routes(config)
    root = ET.parse(config.path("route_file")).getroot()
    routes = {route.get("id"): route.get("edges", "").split() for route in root.findall("route")}
    assert all(vehicle.get("departLane") == "best" for vehicle in root.findall("vehicle"))
    assert all(vehicle.get("departSpeed") == "max" for vehicle in root.findall("vehicle"))
    assert all(float(vehicle.get("departPos", "-1")) >= 0.0 for vehicle in root.findall("vehicle"))
    assert all(
        routes[f"route_{movement_id}"] == list(plans[movement_id].route_edges)
        for movement_id in MOVEMENT_IDS
    )
    assert all(
        row["distance_to_stop_line_at_departure"] == 65.0
        for row in summary["upstream_route_extension"].values()
    )


def _test_config(
    *, seed: int, name: str, vehicles_per_hour: int = 720, horizon: int = 200
) -> TrafficConfig:
    base = load_traffic_config(CONFIG_PATH, PROJECT_ROOT)
    raw = copy.deepcopy(base.raw)
    raw["seed"] = seed
    raw["target_vehicles_per_hour"] = vehicles_per_hour
    raw["warmup_seconds"] = 20
    raw["simulation_seconds"] = horizon - 20
    raw["cooldown_seconds"] = 60
    raw["paths"]["route_file"] = f"outputs/mixed_traffic/tests/{name}.rou.xml"
    raw["paths"]["generation_summary"] = (
        f"outputs/mixed_traffic/tests/{name}_summary.json"
    )
    raw["paths"]["output_dir"] = f"outputs/mixed_traffic/tests/{name}_episode"
    return TrafficConfig(
        source_path=CONFIG_PATH,
        project_root=PROJECT_ROOT,
        raw=raw,
    )


def _param(vehicle: ET.Element, key: str) -> str:
    for param in vehicle.findall("param"):
        if param.get("key") == key:
            return param.get("value", "")
    return ""
