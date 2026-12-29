"""Bind migrated metadata to the network actually selected for an episode."""
from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def load_runtime_movement_map(
    map_path: Path, net_path: Path, junction_id: str,
) -> dict:
    movement_map = json.loads(Path(map_path).read_text(encoding="utf-8"))
    network = Path(net_path).resolve(strict=True)
    declared_junction = str(movement_map.get("sumo_junction_id") or
                            movement_map.get("target_opendrive_junction_id") or "")
    if declared_junction != str(junction_id):
        raise ValueError("Movement map and episode junction IDs differ")
    center = None
    for _, element in ET.iterparse(network, events=("end",)):
        if element.tag == "junction" and element.attrib.get("id") == str(junction_id):
            center = (float(element.attrib["x"]), float(element.attrib["y"]))
            break
        element.clear()
    if center is None or not all(math.isfinite(value) for value in center):
        raise ValueError(f"Network has no finite center for junction {junction_id}: {network}")
    # `source` in a distributed JSON is provenance, not a runtime dependency.
    # Consumers such as _joint_junction_center must inspect the active net,
    # even when the old machine's source path happens to exist locally.
    movement_map["source_provenance"] = movement_map.get("source")
    movement_map["source"] = str(network)
    movement_map["runtime_junction_center"] = list(center)
    return movement_map
