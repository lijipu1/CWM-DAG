from pathlib import Path

from src.network.opendrive import parse_opendrive


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_parse_chongqing_opendrive_counts() -> None:
    summary = parse_opendrive(PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr")

    assert summary.road_count == 122
    assert summary.junction_count == 4
    assert set(summary.junctions) == {"67", "82", "99", "114"}
    assert summary.signal_count == 0
    assert summary.signal_reference_count == 0
    assert summary.controller_count == 0


def test_target_opendrive_junction_114_connections() -> None:
    summary = parse_opendrive(PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr")
    junction = summary.junctions["114"]

    assert len(junction.connections) == 20
    assert len(junction.incoming_roads) > 0
    assert len(junction.connecting_roads) == 20
    assert junction.lane_link_count >= 20

