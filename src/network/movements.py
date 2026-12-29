from __future__ import annotations

from typing import Any

from .geojson import GeoJsonJunction, classify_gate_approach


def build_geojson_movement_map(junction: GeoJsonJunction) -> dict[str, Any]:
    movements: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for approach in ("north", "east", "south", "west"):
        for turn in ("left", "straight", "right"):
            entry = {
                "movement": f"{approach}_{turn}",
                "approach": approach,
                "turn": turn,
                "source": "geojson_gate_turn_relation",
                "candidates": [],
                "connected": False,
            }
            movements.append(entry)
            by_key[(approach, turn)] = entry

    for gate in junction.gates:
        approach = classify_gate_approach(junction.center, gate.center)
        turn = _normalize_turn(gate.turn_relation)
        if approach is None or turn is None:
            continue
        entry = by_key[(approach, turn)]
        entry["candidates"].append(gate.to_dict())
        entry["connected"] = True

    return {
        "source": "geojson",
        "geojson_junction_id": junction.junction_id,
        "movements": movements,
        "all_connected": all(entry["connected"] for entry in movements),
    }


def _normalize_turn(turn: str | None) -> str | None:
    if turn is None:
        return None
    normalized = turn.strip().lower()
    if normalized in {"left", "straight", "right"}:
        return normalized
    return None

