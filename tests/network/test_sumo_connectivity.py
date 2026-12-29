from pathlib import Path

from src.network.sumo import (
    analyze_netconvert_warnings,
    build_sumo_movement_map,
    diagnose_missing_movements,
    find_sumo_junction_for_opendrive,
    junction_connection_inventory,
    outgoing_inventory_for_incoming_edge,
    parse_sumo_net,
    screen_candidate_junctions,
    target_junction_details,
)
from src.network.opendrive import parse_opendrive


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_NET = Path(__file__).resolve().parent / "fixtures" / "simple.net.xml"
CHONGQING_NET = PROJECT_ROOT / "data" / "sumo" / "chongqing_full.net.xml"


def test_sumo_fixture_has_no_traffic_lights() -> None:
    net = parse_sumo_net(FIXTURE_NET)

    assert not net.has_traffic_lights
    assert net.statistics()["traffic_light_junctions"] == []
    assert net.statistics()["traffic_light_count"] == 0


def test_find_target_sumo_junction_and_edges() -> None:
    opendrive = parse_opendrive(PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr")
    net = parse_sumo_net(FIXTURE_NET)
    sumo_id = find_sumo_junction_for_opendrive(net, opendrive, "114")
    details = target_junction_details(net, sumo_id or "")

    assert sumo_id == "114"
    assert details["incoming_edges"] == ["east_in", "north_in", "south_in", "west_in"]
    assert details["outgoing_edges"] == ["east_out", "north_out", "south_out", "west_out"]
    assert details["counts"]["junction_internal_lanes"] == 12


def test_auto_movement_map_has_12_connected_movements() -> None:
    net = parse_sumo_net(FIXTURE_NET)
    movement_map = build_sumo_movement_map(net, "114")

    assert len(movement_map["movements"]) == 12
    assert movement_map["all_connected"]
    assert all(entry["connectivity_verified"] for entry in movement_map["movements"])


def test_chongqing_sumo_net_statistics_and_target() -> None:
    opendrive = parse_opendrive(PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr")
    net = parse_sumo_net(CHONGQING_NET)
    sumo_id = find_sumo_junction_for_opendrive(net, opendrive, "114")
    details = target_junction_details(net, sumo_id or "")

    assert net.statistics()["junction_count"] == 79
    assert net.statistics()["edge_count"] == 360
    assert net.statistics()["lane_count"] == 846
    assert net.statistics()["connection_count"] == 858
    assert net.statistics()["traffic_light_count"] == 0
    assert sumo_id == "114"
    assert details["counts"]["incoming_lanes"] == 12
    assert details["counts"]["outgoing_lanes"] == 12
    assert details["counts"]["internal_lanes"] == 20
    assert details["counts"]["lane_connections"] == 18


def test_chongqing_target_movements_use_real_sumo_connections() -> None:
    net = parse_sumo_net(CHONGQING_NET)
    movement_map = build_sumo_movement_map(net, "114")
    by_name = {movement["movement"]: movement for movement in movement_map["movements"]}

    assert movement_map["connected_count"] == 10
    assert movement_map["total_count"] == 12
    assert not movement_map["all_connected"]
    assert not by_name["W_R"]["connectivity_verified"]
    assert not by_name["N_R"]["connectivity_verified"]
    assert by_name["W_R"]["connection_lanes"] == []
    assert by_name["N_R"]["connection_lanes"] == []


def test_chongqing_target_connection_inventory_uses_lane_geometry() -> None:
    net = parse_sumo_net(CHONGQING_NET)
    inventory = junction_connection_inventory(net, "114")
    edge_34 = outgoing_inventory_for_incoming_edge(net, "114", "34")
    edge_58 = outgoing_inventory_for_incoming_edge(net, "114", "58")

    assert len(inventory) == 18
    assert {row["auto_turn"] for row in inventory} >= {"Left", "Straight", "Right"}
    assert {row["outgoing_edge"] for row in edge_34} == {"36", "-58"}
    assert {row["outgoing_edge"] for row in edge_58} == {"15", "36"}
    assert {row["auto_turn"] for row in edge_34} == {"Straight", "Left"}
    assert {row["auto_turn"] for row in edge_58} == {"Straight", "Left"}


def test_missing_right_turns_are_sumo_network_missing_connections() -> None:
    opendrive = parse_opendrive(PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr")
    net = parse_sumo_net(CHONGQING_NET)
    movement_map = build_sumo_movement_map(net, "114")
    diagnosis = diagnose_missing_movements(
        net=net,
        opendrive=opendrive,
        sumo_junction_id="114",
        opendrive_junction_id="114",
        movement_map=movement_map,
        movement_names=("W_R", "N_R"),
    )
    by_name = {item["movement"]: item for item in diagnosis["diagnoses"]}

    assert by_name["W_R"]["cause_code"] == "B"
    assert by_name["W_R"]["geometry_right_outgoing_edge"] == "15"
    assert by_name["W_R"]["opendrive_evidence"]["lane_link_count"] == 1
    assert by_name["N_R"]["cause_code"] == "B"
    assert by_name["N_R"]["geometry_right_outgoing_edge"] == "-34"
    assert by_name["N_R"]["opendrive_evidence"]["lane_link_count"] == 1


def test_candidate_screening_recommends_complete_unsignalized_junction() -> None:
    opendrive = parse_opendrive(PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr")
    net = parse_sumo_net(CHONGQING_NET)
    report = screen_candidate_junctions(
        net,
        opendrive,
        ("67", "82", "99", "114"),
        PROJECT_ROOT / "data" / "sumo" / "netconvert.stderr.txt",
    )
    by_id = {
        row["opendrive_junction_id"]: row for row in report["screened_junctions"]
    }

    assert by_id["67"]["total_connected_count"] == 10
    assert by_id["82"]["total_connected_count"] == 12
    assert by_id["99"]["total_connected_count"] == 10
    assert by_id["114"]["total_connected_count"] == 10
    assert report["has_12_of_12_candidate"]
    assert report["recommended"]["opendrive_junction_id"] == "82"
    assert report["recommended"]["sumo_junction_id"] == "82"


def test_netconvert_warnings_are_peripheral_to_target() -> None:
    net = parse_sumo_net(CHONGQING_NET)
    movement_map = build_sumo_movement_map(net, "114")
    audit = analyze_netconvert_warnings(
        PROJECT_ROOT / "data" / "sumo" / "netconvert.stderr.txt",
        net,
        "114",
        movement_map,
    )

    assert audit["warning_count"] == 11
    assert not audit["warnings_affect_target"]
    assert audit["target_affecting_warnings"] == []
