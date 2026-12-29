#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.conflict_pairs import is_coordination_conflict  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build executed-candidate online risk labels from reservation shadow "
            "features and the following SUMO trajectory."
        )
    )
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gate-episode-count", type=int, default=2)
    parser.add_argument("--horizon-steps", type=int, default=25)
    parser.add_argument("--collision-distance-m", type=float, default=4.0)
    args = parser.parse_args()
    result = build_onpolicy_risk_dataset(
        collection=args.collection.resolve(),
        output_dir=args.output_dir.resolve(),
        gate_episode_count=args.gate_episode_count,
        horizon_steps=args.horizon_steps,
        collision_distance_m=args.collision_distance_m,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def build_onpolicy_risk_dataset(
    *,
    collection: Path,
    output_dir: Path,
    gate_episode_count: int,
    horizon_steps: int,
    collision_distance_m: float,
) -> dict[str, Any]:
    audit_paths = sorted(
        collection.rglob("reservation_diffusion_conditions.npz")
    )
    if gate_episode_count < 2 or len(audit_paths) <= gate_episode_count:
        raise ValueError("Online risk data require fit and disjoint gate episodes.")
    if horizon_steps <= 0 or collision_distance_m <= 0.0:
        raise ValueError("Online risk label horizon or distance is invalid.")
    conflict = _json(
        ROOT / "data/metadata/junction_82_conflict_matrix.json"
    ).get("matrix", {})
    features: list[np.ndarray] = []
    labels: list[float] = []
    minimum_distances: list[float] = []
    episode_ids: list[int] = []
    split: list[int] = []
    simulation_times: list[float] = []
    candidate_ids: list[str] = []
    skipped_unexecuted = 0
    skipped_without_conflict_pairs = 0
    excluded_unsafe_episodes: list[dict[str, Any]] = []
    gate_start = len(audit_paths) - gate_episode_count
    for episode_index, audit_path in enumerate(audit_paths):
        episode_dir = audit_path.parent.parent
        summary = _json(episode_dir / "episode_summary.json")
        if not bool(summary.get("reservation_shadow_only")):
            raise RuntimeError(
                f"Online risk labels require shadow-only execution: {episode_dir}"
            )
        if int(summary.get("curriculum_seed", -1)) == 100:
            raise RuntimeError("Held-out seed 100 entered online risk data.")
        hard_error_reasons = _episode_hard_error_reasons(summary)
        if hard_error_reasons:
            excluded_unsafe_episodes.append(
                {
                    "episode": episode_dir.parent.name,
                    "curriculum_seed": int(summary.get("curriculum_seed", -1)),
                    "reasons": list(hard_error_reasons),
                }
            )
            continue
        trajectory = _trajectory_by_time(
            episode_dir / "vehicle_trajectory.csv"
        )
        decisions = {
            _time_key(float(row["simulation_time"])): row
            for row in _csv_rows(episode_dir / "phase_decisions.csv")
        }
        with np.load(audit_path, allow_pickle=False) as payload:
            condition_index = np.asarray(
                payload["prediction_condition_index"], np.int32
            )
            risk_feature = np.asarray(payload["risk_feature"], np.float32)
            agent_id = np.asarray(payload["agent_id"]).astype(str)
            all_candidate_id = np.asarray(payload["candidate_id"]).astype(str)
            planning_time = np.asarray(payload["planning_time"], np.float32)
        if not (
            len(condition_index) == len(risk_feature) == len(agent_id)
            and np.all((0 <= condition_index) & (condition_index < len(planning_time)))
        ):
            raise ValueError(f"Prediction audit rows do not align: {audit_path}")
        for row_index, source_index in enumerate(condition_index):
            now = float(planning_time[source_index])
            candidate_id = str(all_candidate_id[source_index])
            decision = decisions.get(_time_key(now))
            if (
                decision is None
                or decision.get("selected_reservation_candidate_id", "")
                != candidate_id
            ):
                skipped_unexecuted += 1
                continue
            current = trajectory.get(_time_key(now), {})
            vehicle_ids = [
                str(value) for value in agent_id[row_index] if str(value)
            ]
            pairs = [
                (left, right)
                for left_index, left in enumerate(vehicle_ids)
                for right in vehicle_ids[left_index + 1 :]
                if left in current
                and right in current
                and is_coordination_conflict(
                    conflict,
                    current[left]["movement_id"],
                    current[right]["movement_id"],
                )
            ]
            if not pairs:
                minimum_distance = math.inf
                skipped_without_conflict_pairs += 1
            else:
                distances = []
                for step in range(1, horizon_steps + 1):
                    future = trajectory.get(_time_key(now + step * 0.2), {})
                    for left, right in pairs:
                        if left not in future or right not in future:
                            continue
                        distances.append(
                            math.hypot(
                                float(future[left]["x"])
                                - float(future[right]["x"]),
                                float(future[left]["y"])
                                - float(future[right]["y"]),
                            )
                        )
                minimum_distance = min(distances, default=math.inf)
            features.append(risk_feature[row_index])
            labels.append(float(minimum_distance <= collision_distance_m))
            minimum_distances.append(minimum_distance)
            episode_ids.append(episode_index + 1)
            split.append(int(episode_index >= gate_start))
            simulation_times.append(now)
            candidate_ids.append(candidate_id)
    feature_array = np.asarray(features, np.float32)
    label_array = np.asarray(labels, np.float32)
    split_array = np.asarray(split, np.int8)
    if (
        feature_array.ndim != 2
        or not len(feature_array)
        or not np.isfinite(feature_array).all()
        or not np.any(split_array == 0)
        or not np.any(split_array == 1)
    ):
        raise RuntimeError("Built online risk dataset is empty or invalid.")
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / "reservation_onpolicy_risk.npz"
    np.savez_compressed(
        data_path,
        risk_feature=feature_array,
        target=label_array,
        minimum_conflict_distance_m=np.asarray(
            minimum_distances, np.float32
        ),
        episode_id=np.asarray(episode_ids, np.int32),
        is_gate=split_array,
        simulation_time=np.asarray(simulation_times, np.float32),
        candidate_id=np.asarray(candidate_ids, dtype="U64"),
    )
    fit = split_array == 0
    gate = split_array == 1
    result = {
        "schema_version": "reservation_onpolicy_risk_dataset_v1",
        "collection": str(collection),
        "data_path": str(data_path),
        "data_sha256": _sha256(data_path),
        "episode_count": len(audit_paths),
        "fit_episode_count": gate_start,
        "gate_episode_count": gate_episode_count,
        "sample_count": len(feature_array),
        "fit_sample_count": int(fit.sum()),
        "gate_sample_count": int(gate.sum()),
        "fit_positive_count": int(label_array[fit].sum()),
        "gate_positive_count": int(label_array[gate].sum()),
        "unsafe_episode_excluded_count": len(excluded_unsafe_episodes),
        "unsafe_episodes_excluded": excluded_unsafe_episodes,
        "skipped_unexecuted_candidate_count": skipped_unexecuted,
        "sample_without_conflict_pairs_count": (
            skipped_without_conflict_pairs
        ),
        "horizon_steps": horizon_steps,
        "trajectory_step_seconds": 0.2,
        "collision_distance_m": collision_distance_m,
        "label_semantics": (
            "executed_candidate_future_25_step_conflicting_movement_pair_"
            "center_distance_le_4m_same_movement_excluded"
        ),
        "same_movement_pairs_excluded": True,
        "longitudinal_safety_owner": "sumo_car_following_plus_vehicle_ttc_gate",
        "seed100_access_count": 0,
        "approved_for_risk_head_finetuning": bool(
            int(fit.sum()) >= 20 and int(gate.sum()) >= 10
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    return result


def _episode_hard_error_reasons(summary: dict[str, Any]) -> tuple[str, ...]:
    reasons: list[str] = []
    counters = summary.get("hard_counters", {})
    if isinstance(counters, dict):
        reasons.extend(
            f"hard_counter:{name}"
            for name, value in sorted(counters.items())
            if int(value) > 0
        )
    warning_counts = summary.get("sumo_warning_counts", {})
    if isinstance(warning_counts, dict):
        controlled_emergency = int(
            warning_counts.get(
                "controlled_emergency_braking_count",
                warning_counts.get("emergency_braking_count", 0),
            )
        )
        if controlled_emergency > 0:
            reasons.append("controlled_emergency_braking")
    for name in ("collision_count", "deadlock_count", "teleport_count"):
        if int(summary.get(name, 0)) > 0 and not any(
            reason == f"hard_counter:{name}" for reason in reasons
        ):
            reasons.append(name)
    supervision_failure = summary.get("supervision_failure")
    if isinstance(supervision_failure, dict) and not reasons:
        reasons.append(
            f"supervision_failure:{supervision_failure.get('code', 'unknown')}"
        )
    return tuple(reasons)


def _trajectory_by_time(
    path: Path,
) -> dict[int, dict[str, dict[str, str]]]:
    result: dict[int, dict[str, dict[str, str]]] = {}
    for row in _csv_rows(path):
        result.setdefault(_time_key(float(row["simulation_time"])), {})[
            row["vehicle_id"]
        ] = row
    return result


def _time_key(value: float) -> int:
    return int(round(float(value) * 5.0))


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
