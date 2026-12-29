import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from src.network.opendrive import parse_opendrive
from src.network.sumo import (
    build_sumo_movement_map,
    find_sumo_junction_for_opendrive,
    parse_sumo_net,
    target_junction_details,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NET_PATH = PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml"
XODR_PATH = PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr"
ROUTE_PATH = PROJECT_ROOT / "data" / "sumo" / "routes" / "junction_82_smoke.rou.xml"
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "movement_map.json"


def test_target_junction_is_82() -> None:
    _ensure_validation_outputs()
    movement_map = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    assert movement_map["target_opendrive_junction_id"] == "82"
    assert movement_map["sumo_junction_id"] == "82"


def test_junction_82_has_four_incoming_edges() -> None:
    details = _target_details()

    assert details["counts"]["incoming_edges"] == 4
    assert details["incoming_edges"] == ["-23", "-30", "-54", "-66"]


def test_junction_82_has_four_outgoing_edges() -> None:
    details = _target_details()

    assert details["counts"]["outgoing_edges"] == 4
    assert details["outgoing_edges"] == ["23", "30", "54", "66"]


def test_all_12_movements_connected() -> None:
    movement_map = build_sumo_movement_map(parse_sumo_net(NET_PATH), "82")

    assert movement_map["connected_count"] == 12
    assert movement_map["total_count"] == 12
    assert movement_map["all_connected"]
    assert all(movement["connectivity_verified"] for movement in movement_map["movements"])
    assert all(movement["internal_lanes"] for movement in movement_map["movements"])


def test_junction_82_priority_contract_matches_sumo_request_matrix() -> None:
    movement_map = build_sumo_movement_map(parse_sumo_net(NET_PATH), "82")
    contract = movement_map["sumo_priority_contract"]
    relations = {
        (item["priority_movement"], item["yielding_movement"])
        for item in contract["priority_relations"]
    }

    assert contract["schema_version"] == "sumo_movement_priority_contract_v1"
    assert contract["source"] == "sumo_junction_request_response_matrix"
    assert contract["movement_link_indices"]["W_S"] == [9, 10]
    assert contract["movement_link_indices"]["N_S"] == [13, 14]
    assert ("W_S", "N_S") in relations
    assert ("N_S", "W_S") not in relations


def test_all_routes_valid() -> None:
    _ensure_validation_outputs()
    _ensure_smoke_outputs()
    movement_map = {
        movement["movement"]: movement
        for movement in json.loads(METADATA_PATH.read_text(encoding="utf-8"))["movements"]
    }
    root = ET.parse(ROUTE_PATH).getroot()
    routes = {route.get("id"): route.get("edges", "").split() for route in root.findall("route")}
    vehicles = root.findall("vehicle")

    assert len(routes) == 12
    assert len(vehicles) == 12
    assert root.findall("flow") == []
    assert [vehicle.get("depart") for vehicle in vehicles] == [
        str(value) for value in range(0, 120, 10)
    ]
    for movement_id, movement in movement_map.items():
        assert routes[f"route_{movement_id}"] == movement["route_edges"]
        assert movement["connectivity_verified"]
        assert movement["connection_lanes"]


def _target_details() -> dict:
    opendrive = parse_opendrive(XODR_PATH)
    net = parse_sumo_net(NET_PATH)
    sumo_id = find_sumo_junction_for_opendrive(net, opendrive, "82")
    assert sumo_id == "82"
    return target_junction_details(net, sumo_id)


def _ensure_validation_outputs() -> None:
    if METADATA_PATH.exists():
        data = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        if data.get("sumo_junction_id") == "82" and data.get("connected_count") == 12:
            return
    subprocess.run(
        [sys.executable, "scripts/02_validate_network.py", "--junction-id", "82"],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _ensure_smoke_outputs() -> None:
    if ROUTE_PATH.exists():
        return
    subprocess.run(
        [sys.executable, "scripts/04_smoke_test_movements.py"],
        cwd=PROJECT_ROOT,
        check=True,
    )
