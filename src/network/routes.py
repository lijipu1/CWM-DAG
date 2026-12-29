from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class SmokeVehicleSpec:
    vehicle_id: str
    movement_id: str
    depart_time: float
    route_edges: tuple[str, ...]
    depart_lane: str
    expected_outgoing_edge: str
    expected_internal_edges: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "movement_id": self.movement_id,
            "depart_time": self.depart_time,
            "route_edges": list(self.route_edges),
            "depart_lane": self.depart_lane,
            "expected_outgoing_edge": self.expected_outgoing_edge,
            "expected_internal_edges": list(self.expected_internal_edges),
        }


def build_smoke_vehicle_specs(
    movement_map: dict[str, Any], depart_step: int = 10
) -> list[SmokeVehicleSpec]:
    specs: list[SmokeVehicleSpec] = []
    for index, movement in enumerate(movement_map["movements"]):
        if not movement["connectivity_verified"]:
            raise ValueError(
                f"Movement {movement['movement']} is not SUMO-connected."
            )
        if not movement["connection_lanes"]:
            raise ValueError(f"Movement {movement['movement']} has no lane connection.")
        connection = movement["connection_lanes"][0]
        route_edges = tuple(movement["route_edges"])
        internal_edges = tuple(
            edge
            for edge in connection.get("path_edges", [])
            if isinstance(edge, str) and edge.startswith(":")
        )
        specs.append(
            SmokeVehicleSpec(
                vehicle_id=f"veh_{movement['movement']}",
                movement_id=movement["movement"],
                depart_time=float(index * depart_step),
                route_edges=route_edges,
                depart_lane=_lane_index(connection["from_lane"]),
                expected_outgoing_edge=movement["outgoing_edge"],
                expected_internal_edges=internal_edges,
            )
        )
    return specs


def write_smoke_routes(route_path: Path, specs: list[SmokeVehicleSpec]) -> None:
    route_path = Path(route_path)
    route_path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("routes")
    ET.SubElement(
        root,
        "vType",
        {
            "id": "passenger",
            "vClass": "passenger",
            "length": "5.00",
            "minGap": "2.50",
            "accel": "2.60",
            "decel": "4.50",
            "sigma": "0.50",
        },
    )
    for spec in specs:
        route_id = f"route_{spec.movement_id}"
        ET.SubElement(
            root,
            "route",
            {"id": route_id, "edges": " ".join(spec.route_edges)},
        )
        ET.SubElement(
            root,
            "vehicle",
            {
                "id": spec.vehicle_id,
                "type": "passenger",
                "route": route_id,
                "depart": _format_time(spec.depart_time),
                "departLane": spec.depart_lane,
                "departSpeed": "max",
            },
        )
    _write_xml(route_path, root)


def write_smoke_sumocfg(
    cfg_path: Path,
    net_path: Path,
    route_path: Path,
    *,
    begin_time: float = 0.0,
    end_time: float = 300.0,
    step_length: float = 1.0,
) -> None:
    cfg_path = Path(cfg_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("configuration")
    input_node = ET.SubElement(root, "input")
    ET.SubElement(
        input_node,
        "net-file",
        {"value": _relative_or_absolute(net_path, cfg_path.parent)},
    )
    ET.SubElement(
        input_node,
        "route-files",
        {"value": _relative_or_absolute(route_path, cfg_path.parent)},
    )
    time_node = ET.SubElement(root, "time")
    ET.SubElement(time_node, "begin", {"value": _format_time(begin_time)})
    ET.SubElement(time_node, "end", {"value": _format_time(end_time)})
    ET.SubElement(time_node, "step-length", {"value": _format_time(step_length)})
    _write_xml(cfg_path, root)


def _lane_index(lane_id: str | None) -> str:
    if not lane_id or "_" not in lane_id:
        return "best"
    return lane_id.rsplit("_", 1)[1]


def _format_time(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _relative_or_absolute(path: Path, base_dir: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(base_dir.resolve()))
    except ValueError:
        return str(path)


def _write_xml(path: Path, root: ET.Element) -> None:
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
