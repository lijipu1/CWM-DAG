from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.models.diffusion_dataset import (
    JOINT_DEVELOPMENT_SEED_CONTRACT,
    JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
)
from src.models.joint_counterfactual_dataset_builder import (
    JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
)
from src.training.joint_counterfactual_policy_dataset import _group_id


JOINT_GRAPH_TRAJECTORY_DATASET_SCHEMA = JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA


def build_joint_graph_trajectory_dataset(
    *,
    policy_dataset_dir: Path,
    counterfactual_branch_dir: Path,
    output_dir: Path,
    train_seeds: Sequence[int],
    validation_seeds: Sequence[int],
    blind_test_seeds: Sequence[int] = (),
    position_scale_meters: float = 100.0,
    speed_scale_mps: float = 20.0,
    acceleration_scale_mps2: float = 10.0,
) -> dict[str, Any]:
    """Build plan-conditioned trajectories from the exact graph-policy branches."""

    positive = (
        position_scale_meters,
        speed_scale_mps,
        acceleration_scale_mps2,
    )
    if min(positive) <= 0.0:
        raise ValueError("Joint graph trajectory normalization must be positive.")
    policy_dir = Path(policy_dataset_dir).resolve()
    branch_dir = Path(counterfactual_branch_dir).resolve()
    output_dir = Path(output_dir).resolve()
    policy_manifest = _read_json(policy_dir / "manifest.json")
    branch_manifest = _read_json(branch_dir / "manifest.json")
    policy_path = _resolve_payload(
        policy_manifest,
        "data_path",
        policy_dir,
        "joint_counterfactual_policy_v1.npz",
    )
    branch_path = _resolve_payload(
        branch_manifest,
        "data_path",
        branch_dir,
        "joint_counterfactual_branches.jsonl",
    )
    _validate_sources(
        policy_manifest=policy_manifest,
        policy_path=policy_path,
        branch_manifest=branch_manifest,
        branch_path=branch_path,
        branch_manifest_path=branch_dir / "manifest.json",
    )
    with np.load(policy_path, allow_pickle=False) as source:
        policy = {key: np.asarray(source[key]) for key in source.files}

    split_seeds = tuple(
        tuple(int(value) for value in values)
        for values in (train_seeds, validation_seeds, blind_test_seeds)
    )
    available_seeds = {int(value) for value in np.unique(policy["seed"])}
    _validate_seed_split(split_seeds, available_seeds=available_seeds)
    horizon, trajectory_step_seconds = _trajectory_contract(branch_manifest)
    count = len(policy["seed"])
    maximum_agents = int(policy["agent_mask"].shape[1])
    if maximum_agents != 64 or policy["agent_condition"].shape != (count, 64, 27):
        raise ValueError("Joint graph policy agent condition has an invalid shape.")

    trajectory = np.zeros((count, horizon, 64, 4), np.float32)
    trajectory_mask = np.zeros((count, horizon, 64), np.float32)
    phase_embedding = np.zeros((count, 128), np.float32)
    agent_ids = np.full((count, 64), "", dtype="U96")
    branch_strategy = np.empty(count, dtype="U48")
    seen = np.zeros(count, bool)
    inferred_center: np.ndarray | None = None
    lookup = {
        (str(group), str(strategy)): index
        for index, (group, strategy) in enumerate(
            zip(policy["group_id"], policy["branch_strategy"], strict=True)
        )
    }
    if len(lookup) != count:
        raise ValueError("Joint graph policy has duplicate group-strategy rows.")
    with branch_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = (_group_id(row), str(row["branch_strategy"]))
            output_index = lookup.get(key)
            if output_index is None:
                continue
            if seen[output_index]:
                raise ValueError(f"Duplicate Joint graph trajectory row: {key}")
            center = _encode_row(
                row=row,
                output_index=output_index,
                horizon=horizon,
                trajectory=trajectory,
                trajectory_mask=trajectory_mask,
                phase_embedding=phase_embedding,
                agent_ids=agent_ids,
                branch_strategy=branch_strategy,
                policy=policy,
                position_scale_meters=position_scale_meters,
                speed_scale_mps=speed_scale_mps,
                acceleration_scale_mps2=acceleration_scale_mps2,
            )
            if inferred_center is None:
                inferred_center = center
            elif float(np.max(np.abs(center - inferred_center))) > 2.0e-2:
                raise ValueError(
                    "Joint graph branches imply different junction centers."
                )
            seen[output_index] = True
    if not seen.all():
        missing = np.flatnonzero(~seen)
        raise ValueError(
            f"Joint graph trajectory corpus is missing {len(missing)} policy rows."
        )
    if inferred_center is None:
        raise RuntimeError("Joint graph trajectory corpus is empty.")

    arrays = {
        "trajectory": trajectory,
        "rssm_latent": np.asarray(policy["latent"], np.float32),
        "phase_embedding": phase_embedding,
        "agent_mask": np.asarray(policy["agent_mask"], np.float32),
        "trajectory_mask": trajectory_mask,
        "agent_condition": np.asarray(policy["agent_condition"], np.float32),
        "seed": np.asarray(policy["seed"], np.int32),
        "sample_origin": np.ones(count, np.uint8),
        "counterfactual_group_id": np.asarray(policy["group_id"]).astype("U256"),
        "branch_strategy": branch_strategy,
        "agent_id": agent_ids,
        "simulation_time": np.asarray(policy["simulation_time"], np.float32),
    }
    for name, value in arrays.items():
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError(f"Joint graph trajectory {name} contains NaN or Inf.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(output_dir / f"{name}.npy", value, allow_pickle=False)
    content_files = [f"{name}.npy" for name in sorted(arrays)]
    manifest: dict[str, Any] = {
        "schema_version": JOINT_GRAPH_TRAJECTORY_DATASET_SCHEMA,
        "development_seed_contract": JOINT_DEVELOPMENT_SEED_CONTRACT,
        "development_only": True,
        "sample_count": count,
        "counterfactual_group_count": int(len(np.unique(policy["group_id"]))),
        "train_seeds": list(split_seeds[0]),
        "validation_seeds": list(split_seeds[1]),
        "validation_seed": int(split_seeds[1][0]),
        "blind_test_seeds": list(split_seeds[2]),
        "seed100_access_count": 0,
        "config": {
            "condition_dimension": int(policy["latent"].shape[-1] + 128),
            "horizon": horizon,
            "maximum_agents": 64,
            "trajectory_dimensions": 4,
            "agent_condition_dimension": 27,
            "trajectory_step_seconds": trajectory_step_seconds,
            "trajectory_horizon_seconds": horizon * trajectory_step_seconds,
            "trajectory_position_semantics": "relative_to_current_agent_state",
        },
        "normalization": {
            "position_scale_meters": position_scale_meters,
            "speed_scale_mps": speed_scale_mps,
            "acceleration_scale_mps2": acceleration_scale_mps2,
            "inferred_junction_center_meters": inferred_center.tolist(),
        },
        "label_semantics": JOINT_COUNTERFACTUAL_LABEL_SEMANTICS,
        "causal_source_latent": True,
        "posterior_action_semantics": "previous_joint_action_t_minus_1",
        "current_joint_action_in_source_latent_count": 0,
        "approved_counterfactual_branch_source": True,
        "approved_for_joint_plan_trajectory_training": True,
        "approved_for_control": False,
        "all_rows_same_state_graph_schedule_counterfactuals": True,
        "trajectory_mask_is_temporal": True,
        "content_files": content_files,
        "source_dependencies": {
            "policy_dataset_sha256": str(policy_manifest["data_sha256"]),
            "branch_data_sha256": str(branch_manifest["data_sha256"]),
            "branch_manifest_sha256": _sha256(branch_dir / "manifest.json"),
            "roadside_world_model": str(
                policy_manifest["source_dependencies"]["world_model_checkpoint_sha256"]
            ),
        },
    }
    manifest["content_sha256"] = _directory_hash(output_dir, content_files)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _encode_row(
    *,
    row: Mapping[str, Any],
    output_index: int,
    horizon: int,
    trajectory: np.ndarray,
    trajectory_mask: np.ndarray,
    phase_embedding: np.ndarray,
    agent_ids: np.ndarray,
    branch_strategy: np.ndarray,
    policy: Mapping[str, np.ndarray],
    position_scale_meters: float,
    speed_scale_mps: float,
    acceleration_scale_mps2: float,
) -> np.ndarray:
    ids = np.asarray(row["source_agent_ids"]).astype("U96")
    mask = np.asarray(row["source_agent_mask"], np.float32)
    condition = np.asarray(row["source_agent_condition"], np.float32)
    embedding = np.asarray(row["joint_plan_embedding"], np.float32)
    frames = tuple(row["trajectory"])
    if (
        ids.shape != (64,)
        or mask.shape != (64,)
        or condition.shape != (64, 27)
        or embedding.shape != (128,)
        or len(frames) != horizon
    ):
        raise ValueError("Joint graph trajectory row has incompatible shapes.")
    if int(row["seed"]) != int(policy["seed"][output_index]) or not np.isclose(
        float(row["simulation_time"]),
        float(policy["simulation_time"][output_index]),
        atol=1.0e-5,
    ):
        raise ValueError("Joint graph trajectory row differs from its policy row.")
    np.testing.assert_array_equal(mask, policy["agent_mask"][output_index])
    np.testing.assert_allclose(
        condition, policy["agent_condition"][output_index], atol=1.0e-7
    )
    active_slots = np.flatnonzero(mask > 0.5)
    if not len(active_slots) or np.any(ids[active_slots] == ""):
        raise ValueError("Joint graph trajectory active slot lacks identity.")
    initial_by_id = {
        str(value["vehicle_id"]): value for value in row["initial_vehicles"]
    }
    initial: dict[int, tuple[float, float, float, float]] = {}
    latest: dict[int, tuple[float, float, float, float]] = {}
    centers: list[np.ndarray] = []
    for slot in active_slots:
        vehicle_id = str(ids[slot])
        if vehicle_id not in initial_by_id:
            raise ValueError("Joint graph initial state lacks an active vehicle.")
        state = _vehicle_state(initial_by_id[vehicle_id])
        initial[int(slot)] = state
        latest[int(slot)] = state
        centers.append(
            np.asarray(state[:2], np.float32)
            - condition[slot, :2] * position_scale_meters
        )
    center = np.mean(np.stack(centers), axis=0)
    if float(np.max(np.abs(np.stack(centers) - center))) > 2.0e-2:
        raise ValueError("Joint graph row has inconsistent normalized positions.")
    for horizon_index, frame in enumerate(frames):
        future = {str(value["vehicle_id"]): value for value in frame["vehicles"]}
        for slot in active_slots:
            slot = int(slot)
            vehicle_id = str(ids[slot])
            value = future.get(vehicle_id)
            if value is not None:
                latest[slot] = _vehicle_state(value)
                trajectory_mask[output_index, horizon_index, slot] = 1.0
            x, y, speed, acceleration = latest[slot]
            initial_x, initial_y, _, _ = initial[slot]
            trajectory[output_index, horizon_index, slot] = (
                (x - initial_x) / position_scale_meters,
                (y - initial_y) / position_scale_meters,
                speed / speed_scale_mps,
                acceleration / acceleration_scale_mps2,
            )
    phase_embedding[output_index] = embedding
    agent_ids[output_index] = ids
    branch_strategy[output_index] = str(row["branch_strategy"])
    return np.asarray(center, np.float32)


def _validate_sources(
    *,
    policy_manifest: Mapping[str, Any],
    policy_path: Path,
    branch_manifest: Mapping[str, Any],
    branch_path: Path,
    branch_manifest_path: Path,
) -> None:
    dependencies = policy_manifest.get("source_dependencies") or {}
    checks = {
        "policy_hash": _sha256(policy_path) == policy_manifest.get("data_sha256"),
        "branch_hash": _sha256(branch_path) == branch_manifest.get("data_sha256"),
        "policy_branch_hash": dependencies.get("branch_data_sha256")
        == branch_manifest.get("data_sha256"),
        "policy_branch_manifest": dependencies.get("branch_manifest_sha256")
        == _sha256(branch_manifest_path),
        "actor_on_distribution": bool(
            policy_manifest.get("actor_on_distribution_only")
        ),
        "closed_loop_schedule": bool(
            policy_manifest.get("contains_closed_loop_graph_schedule_condition")
        ),
        "seed100_absent": int(policy_manifest.get("seed100_access_count", -1)) == 0,
    }
    if not all(checks.values()):
        raise ValueError(f"Joint graph trajectory source contract failed: {checks}")


def _validate_seed_split(
    split_seeds: tuple[tuple[int, ...], ...], *, available_seeds: set[int]
) -> None:
    sets = tuple(set(values) for values in split_seeds)
    union = set().union(*sets)
    if (
        not sets[0]
        or len(sets[1]) != 1
        or any(len(values) != len(set(values)) for values in split_seeds)
        or any(
            left & right
            for index, left in enumerate(sets)
            for right in sets[index + 1 :]
        )
        or union != available_seeds
        or 100 in union
    ):
        raise ValueError("Joint graph trajectory seed split is invalid.")


def _trajectory_contract(manifest: Mapping[str, Any]) -> tuple[int, float]:
    scenarios = tuple(manifest.get("scenario_manifests", ()))
    horizons = {int(value["horizon_steps"]) for value in scenarios}
    steps = {round(float(value["trajectory_step_seconds"]), 9) for value in scenarios}
    if len(horizons) != 1 or len(steps) != 1:
        raise ValueError("Joint graph trajectory horizons differ by seed.")
    return horizons.pop(), steps.pop()


def _vehicle_state(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(row["x"]),
        float(row["y"]),
        float(row.get("speed", 0.0)),
        float(row.get("acceleration", 0.0)),
    )


def _resolve_payload(
    manifest: Mapping[str, Any], key: str, directory: Path, fallback: str
) -> Path:
    value = Path(str(manifest.get(key, fallback)))
    return value if value.is_absolute() else (directory / value).resolve()


def _read_json(path: Path) -> dict[str, Any]:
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


def _directory_hash(directory: Path, names: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        with (Path(directory) / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
