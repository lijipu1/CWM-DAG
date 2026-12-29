from __future__ import annotations

import pytest

from src.env.state_reader import _driving_distance_to_stop_line


class _VehicleAPI:
    def __init__(self, *, edge_id: str, lane_id: str, lane_position: float) -> None:
        self.edge_id = edge_id
        self.lane_id = lane_id
        self.lane_position = lane_position
        self.driving_distance_call: tuple[str, str, float, int] | None = None

    def getRoadID(self, vehicle_id: str) -> str:
        return self.edge_id

    def getLaneID(self, vehicle_id: str) -> str:
        return self.lane_id

    def getLanePosition(self, vehicle_id: str) -> float:
        return self.lane_position

    def getDrivingDistance(
        self, vehicle_id: str, edge_id: str, position: float, lane_index: int
    ) -> float:
        self.driving_distance_call = (
            vehicle_id,
            edge_id,
            position,
            lane_index,
        )
        return 12.5


class _LaneAPI:
    def __init__(self, lengths: dict[str, float]) -> None:
        self.lengths = lengths

    def getLength(self, lane_id: str) -> float:
        return self.lengths[lane_id]


class _Libsumo:
    def __init__(
        self,
        *,
        edge_id: str,
        lane_id: str,
        lane_position: float,
        lengths: dict[str, float],
    ) -> None:
        self.vehicle = _VehicleAPI(
            edge_id=edge_id,
            lane_id=lane_id,
            lane_position=lane_position,
        )
        self.lane = _LaneAPI(lengths)


def test_distance_uses_actual_short_target_lane_at_incoming_edge() -> None:
    libsumo = _Libsumo(
        edge_id="-30",
        lane_id="-30_3",
        lane_position=5.573,
        lengths={"-30_0": 50.0, "-30_3": 5.598},
    )

    distance = _driving_distance_to_stop_line(
        libsumo, "icv", "-30", ("-30_3",)
    )

    assert distance == pytest.approx(0.025)
    assert libsumo.vehicle.driving_distance_call is None


def test_distance_stays_visible_during_incoming_edge_lane_change() -> None:
    libsumo = _Libsumo(
        edge_id="-23",
        lane_id="-23_1",
        lane_position=5.294,
        lengths={"-23_0": 5.37, "-23_1": 5.37},
    )

    distance = _driving_distance_to_stop_line(
        libsumo, "icv", "-23", ("-23_0",)
    )

    assert distance == pytest.approx(0.076)
    assert libsumo.vehicle.driving_distance_call is None


def test_upstream_distance_targets_movement_lane_index_and_length() -> None:
    libsumo = _Libsumo(
        edge_id="upstream",
        lane_id="upstream_3",
        lane_position=10.0,
        lengths={"-30_0": 50.0, "-30_3": 5.598},
    )

    distance = _driving_distance_to_stop_line(
        libsumo, "icv", "-30", ("-30_3",)
    )

    assert distance == pytest.approx(12.5)
    assert libsumo.vehicle.driving_distance_call == (
        "icv",
        "-30",
        pytest.approx(5.588),
        3,
    )
