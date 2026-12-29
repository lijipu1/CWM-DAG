from pathlib import Path

from src.network.geojson import parse_geojson
from src.network.opendrive import parse_opendrive


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_parse_chongqing_geojson_junctions() -> None:
    opendrive = parse_opendrive(PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr")
    summary = parse_geojson(
        PROJECT_ROOT / "data" / "raw" / "chongqing_inter.geojson",
        opendrive=opendrive,
    )

    assert summary.feature_count == 1020
    assert summary.feature_type_counts["Junction"] == 4
    assert summary.feature_type_counts["Gate"] == 64
    assert len(summary.junctions) == 4


def test_geojson_target_junction_for_opendrive_114() -> None:
    opendrive = parse_opendrive(PROJECT_ROOT / "data" / "raw" / "chongqing_inter.xodr")
    summary = parse_geojson(
        PROJECT_ROOT / "data" / "raw" / "chongqing_inter.geojson",
        opendrive=opendrive,
    )
    target = summary.target_for_opendrive_junction("114")

    assert target is not None
    assert target.lane_count == 20
    assert target.gate_count == 20
    assert target.center is not None
    assert set(target.turn_relation_counts).issubset({"Left", "Right", "Straight"})

