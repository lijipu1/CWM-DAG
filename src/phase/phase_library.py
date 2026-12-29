from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.network.metadata import write_json
from src.phase.phase import Phase


MOVEMENT_ORDER = {
    movement: index
    for index, movement in enumerate(
        (
            "E_L",
            "E_S",
            "E_R",
            "S_L",
            "S_S",
            "S_R",
            "W_L",
            "W_S",
            "W_R",
            "N_L",
            "N_S",
            "N_R",
        )
    )
}


def build_phase_library(
    *,
    movement_map_path: Path,
    conflict_matrix_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    movement_map = json.loads(Path(movement_map_path).read_text(encoding="utf-8"))
    conflict_matrix = json.loads(Path(conflict_matrix_path).read_text(encoding="utf-8"))
    movement_lookup = {row["movement"]: row for row in movement_map["movements"]}
    movement_ids = sorted(conflict_matrix["movement_ids"], key=_movement_key)
    conflict_free_sets = _enumerate_conflict_free_sets(movement_ids, conflict_matrix["matrix"])
    phases = [_clearance_phase()]
    for index, movement_set in enumerate(conflict_free_sets, start=1):
        phases.append(_phase_from_movements(index, movement_set, movement_lookup, conflict_matrix["matrix"]))
    maximum_parallel = max(len(phase.movement_ids) for phase in phases)
    maximal_phase_ids = [
        phase.phase_id
        for phase in phases
        if len(phase.movement_ids) == maximum_parallel and phase.movement_ids
    ]
    output = {
        "junction_id": "82",
        "source_conflict_matrix": str(Path(conflict_matrix_path)),
        "movement_count": len(movement_ids),
        "phase_count": len(phases),
        "maximum_parallel_movements": maximum_parallel,
        "maximal_phase_ids": maximal_phase_ids,
        "phases": [phase.to_dict() for phase in phases],
    }
    if output_path is not None:
        write_json(Path(output_path), output)
    return output


def load_phase_library(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_phase_conflict_free(movement_ids: list[str] | tuple[str, ...], matrix: dict[str, Any]) -> bool:
    rows = matrix.get("matrix", matrix)
    for index, movement_a in enumerate(movement_ids):
        for movement_b in movement_ids[index + 1 :]:
            if rows[movement_a][movement_b].get("conflict"):
                return False
    return True


def _enumerate_conflict_free_sets(
    movement_ids: list[str],
    matrix: dict[str, dict[str, Any]],
) -> list[tuple[str, ...]]:
    result: set[tuple[str, ...]] = set()

    def extend(prefix: tuple[str, ...], candidates: list[str]) -> None:
        for index, movement_id in enumerate(candidates):
            if all(not matrix[movement_id][existing].get("conflict") for existing in prefix):
                next_prefix = prefix + (movement_id,)
                result.add(next_prefix)
                extend(next_prefix, candidates[index + 1 :])

    extend((), movement_ids)
    return sorted(result, key=lambda item: (len(item), [_movement_key(movement) for movement in item]))


def _clearance_phase() -> Phase:
    return Phase(
        phase_id="phase_clearance",
        movement_ids=(),
        conflict_free=True,
        involved_approaches=(),
        involved_internal_lanes=(),
        maximum_parallel_movements=0,
        geometric_evidence={"clearance": True},
    )


def _phase_from_movements(
    index: int,
    movement_ids: tuple[str, ...],
    movement_lookup: dict[str, dict[str, Any]],
    matrix: dict[str, dict[str, Any]],
) -> Phase:
    involved_lanes = sorted(
        {
            lane_id
            for movement_id in movement_ids
            for lane_id in movement_lookup[movement_id].get("internal_lanes", [])
        }
    )
    pair_checks = []
    for pair_index, movement_a in enumerate(movement_ids):
        for movement_b in movement_ids[pair_index + 1 :]:
            relation = matrix[movement_a][movement_b]
            pair_checks.append(
                {
                    "movement_a": movement_a,
                    "movement_b": movement_b,
                    "conflict": bool(relation.get("conflict")),
                    "conflict_types": relation.get("conflict_types", []),
                    "internal_lanes": relation.get("internal_lanes", []),
                }
            )
    phase_name = "_".join(movement_ids)
    return Phase(
        phase_id=f"phase_{index:03d}_{phase_name}",
        movement_ids=movement_ids,
        conflict_free=True,
        involved_approaches=tuple(sorted({movement[0] for movement in movement_ids}, key=_approach_key)),
        involved_internal_lanes=tuple(involved_lanes),
        maximum_parallel_movements=len(movement_ids),
        geometric_evidence={
            "movement_internal_lanes": {
                movement_id: movement_lookup[movement_id].get("internal_lanes", [])
                for movement_id in movement_ids
            },
            "conflict_free_pair_checks": pair_checks,
        },
    )


def _movement_key(movement_id: str) -> int:
    return MOVEMENT_ORDER.get(movement_id, 999)


def _approach_key(approach: str) -> int:
    return {"E": 0, "S": 1, "W": 2, "N": 3}.get(approach, 99)
