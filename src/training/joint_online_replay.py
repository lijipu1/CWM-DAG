from __future__ import annotations

from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np

from src.agents.roadside.joint_observation import JOINT_OBSERVATION_SCHEMA
from src.agents.roadside.joint_replay import (
    JOINT_ACTION_SEMANTICS,
    JOINT_POSTERIOR_ACTION_SEMANTICS,
    JOINT_REPLAY_SCHEMA,
    JOINT_REWARD_SEMANTICS,
)
from src.control.joint_coordination import JOINT_CONTROL_SEMANTICS
from src.traffic.joint_seed_contract import validate_audited_joint_seed


ONLINE_REPLAY_CORPUS_SCHEMA = JOINT_REPLAY_SCHEMA
DEFAULT_TRAIN_SEEDS = (7, 13, 21)
DEFAULT_VALIDATION_SEED = 42
SEALED_FORMAL_GATE_SEED = 73


def merge_joint_online_replays(
    replay_sources: Sequence[tuple[Path, Path]],
    *,
    output_dir: Path,
    train_seeds: Sequence[int] = DEFAULT_TRAIN_SEEDS,
    validation_seed: int = DEFAULT_VALIDATION_SEED,
    require_teacher_free: bool = True,
    target_effective_reward_weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Merge repeated on-policy episodes while preserving seed isolation.

    Unlike the historical teacher-corpus merger, repeated episodes from the
    same fixed seed are valid. An existing multi-episode corpus can also be
    supplied alongside newly collected episode files for iterative training.
    """

    train_seed_values = tuple(int(seed) for seed in train_seeds)
    validation_seed_value = int(validation_seed)
    allowed_seeds = (*train_seed_values, validation_seed_value)
    if (
        not train_seed_values
        or len(set(train_seed_values)) != len(train_seed_values)
        or validation_seed_value in train_seed_values
        or 100 in allowed_seeds
        or SEALED_FORMAL_GATE_SEED in allowed_seeds
    ):
        raise ValueError("Joint online Replay seed split is invalid.")
    for seed in allowed_seeds:
        validate_audited_joint_seed(seed)
    if not replay_sources:
        raise ValueError("Joint online Replay requires at least one source.")
    target_weights = _validated_target_reward_weights(target_effective_reward_weights)

    contract: tuple[Any, ...] | None = None
    expected_keys: tuple[str, ...] | None = None
    source_hashes: set[str] = set()
    source_records: list[dict[str, Any]] = []
    source_infos: list[dict[str, Any]] = []
    episode_seeds: list[int] = []
    policy_counts: Counter[str] = Counter()
    field_tail_shapes: dict[str, tuple[int, ...]] = {}
    field_dtypes: dict[str, list[np.dtype[Any]]] = {}
    total_transition_count = 0
    first_manifest: dict[str, Any] | None = None

    for replay_path_value, manifest_path_value in replay_sources:
        replay_path = Path(replay_path_value).resolve()
        manifest_path = Path(manifest_path_value).resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        replay_hash = _sha256(replay_path)
        if replay_hash != manifest.get("replay_sha256"):
            raise ValueError(f"Joint online Replay hash mismatch: {replay_path}")
        if replay_hash in source_hashes:
            raise ValueError("Joint online Replay source was supplied twice.")
        source_hashes.add(replay_hash)
        current_contract = _source_contract(manifest)
        if contract is None:
            contract = current_contract
            first_manifest = manifest
        elif current_contract != contract:
            raise ValueError("Joint online Replay source contracts differ.")
        _validate_contract(current_contract, manifest)

        metadata = _npz_array_metadata(replay_path)
        required_agent_fields = {"agent_reward", "agent_reward_components"}
        if not required_agent_fields.issubset(metadata):
            raise ValueError("Joint online Replay is missing slot-local agent reward.")
        maximum_icvs = int(manifest["maximum_icvs"])
        if metadata["agent_reward"][0] != (metadata["reward"][0][0], maximum_icvs):
            raise ValueError("Joint online Replay agent reward shape is invalid.")
        if metadata["agent_reward_components"][0] != (
            metadata["reward"][0][0],
            maximum_icvs,
            len(manifest["reward_components"]),
        ):
            raise ValueError(
                "Joint online Replay agent reward components shape is invalid."
            )
        keys = tuple(sorted(metadata))
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise ValueError("Joint online Replay array fields differ.")
        reward_shape = metadata.get("reward", ((), np.dtype(np.float32)))[0]
        count = int(reward_shape[0]) if reward_shape else 0
        if count <= 0 or any(shape[0] != count for shape, _dtype in metadata.values()):
            raise ValueError("Joint online Replay source arrays are inconsistent.")
        for key, (shape, dtype) in metadata.items():
            tail_shape = tuple(int(value) for value in shape[1:])
            if key in field_tail_shapes and field_tail_shapes[key] != tail_shape:
                raise ValueError("Joint online Replay array shapes differ.")
            field_tail_shapes.setdefault(key, tail_shape)
            field_dtypes.setdefault(key, []).append(dtype)

        validation_keys = (
            "reward",
            "seed",
            "episode_id",
            "is_first",
            "is_terminal",
            "continuation",
            "policy_source",
        )
        if any(key not in metadata for key in validation_keys):
            raise ValueError("Joint online Replay validation fields are incomplete.")
        with np.load(replay_path, allow_pickle=False) as source:
            validation_arrays = {
                key: np.asarray(source[key]) for key in validation_keys
            }
        if np.any(validation_arrays["seed"] == 100):
            raise RuntimeError("seed100 entered Joint online Replay.")
        if np.any(validation_arrays["seed"] == SEALED_FORMAL_GATE_SEED):
            raise RuntimeError("Sealed seed73 entered Joint online Replay.")
        sources = [str(value) for value in validation_arrays["policy_source"]]
        policy_counts.update(sources)
        if require_teacher_free and any(
            "teacher" in value.lower() for value in sources
        ):
            raise ValueError("Teacher-policy rows cannot enter online RL Replay.")

        source_episode_ids = _ordered_unique(validation_arrays["episode_id"])
        episode_id_mapping: dict[int, int] = {}
        for source_episode_id in source_episode_ids:
            indices = np.flatnonzero(
                validation_arrays["episode_id"] == source_episode_id
            )
            _validate_episode(validation_arrays, indices, allowed_seeds=allowed_seeds)
            seed = int(np.unique(validation_arrays["seed"][indices])[0])
            episode_id_mapping[source_episode_id] = len(episode_seeds)
            episode_seeds.append(seed)
        source_episode_count = len(source_episode_ids)
        source_records.append(
            {
                "replay_path": str(replay_path),
                "manifest_path": str(manifest_path),
                "replay_sha256": replay_hash,
                "transition_count": count,
                "episode_count": source_episode_count,
            }
        )
        source_infos.append(
            {
                "replay_path": replay_path,
                "transition_count": count,
                "episode_id_mapping": episode_id_mapping,
            }
        )
        total_transition_count += count

    assert contract is not None and expected_keys is not None
    assert first_manifest is not None
    train_episode_count = sum(seed in train_seed_values for seed in episode_seeds)
    validation_episode_count = sum(
        seed == validation_seed_value for seed in episode_seeds
    )
    if train_episode_count <= 0 or validation_episode_count <= 0:
        raise ValueError(
            "Joint online Replay needs both gradient and isolated validation episodes."
        )

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    replay_path = output / "roadside_joint_replay_v1.npz"
    temporary_replay_path = output / ".roadside_joint_replay_v1.npz.tmp"
    unicode_dtype_audit: dict[str, dict[str, str]] = {}
    output_uncompressed_bytes = 0
    with tempfile.TemporaryDirectory(prefix=".joint_replay_merge_", dir=output) as raw:
        temporary_dir = Path(raw)
        try:
            with zipfile.ZipFile(
                temporary_replay_path,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                allowZip64=True,
            ) as archive:
                for field_index, key in enumerate(expected_keys):
                    source_dtype = np.result_type(*field_dtypes[key])
                    dtype = _merged_field_dtype(
                        key,
                        source_dtype=source_dtype,
                        source_infos=source_infos,
                    )
                    if dtype != source_dtype:
                        unicode_dtype_audit[key] = {
                            "source_result_dtype": str(source_dtype),
                            "output_dtype": str(dtype),
                        }
                    shape = (total_transition_count, *field_tail_shapes[key])
                    output_uncompressed_bytes += int(
                        np.prod(shape, dtype=np.int64) * dtype.itemsize
                    )
                    target_path = temporary_dir / f"{field_index:02d}_{key}.npy"
                    target = np.lib.format.open_memmap(
                        target_path,
                        mode="w+",
                        dtype=dtype,
                        shape=shape,
                    )
                    offset = 0
                    for source_info in source_infos:
                        count = int(source_info["transition_count"])
                        with np.load(
                            source_info["replay_path"], allow_pickle=False
                        ) as source:
                            if target_weights is not None and key == "reward":
                                values = np.sum(
                                    np.asarray(source["reward_components"], np.float32)
                                    * target_weights[None, :],
                                    axis=-1,
                                    dtype=np.float32,
                                ).astype(dtype, copy=False)
                            elif target_weights is not None and key == "agent_reward":
                                values = np.sum(
                                    np.asarray(
                                        source["agent_reward_components"], np.float32
                                    )
                                    * target_weights[None, None, :],
                                    axis=-1,
                                    dtype=np.float32,
                                ).astype(dtype, copy=False)
                            elif (
                                target_weights is not None
                                and key == "effective_reward_weights"
                            ):
                                values = np.broadcast_to(
                                    target_weights,
                                    (count, len(target_weights)),
                                ).astype(dtype, copy=False)
                            else:
                                values = np.asarray(source[key])
                        if values.dtype.kind == "f" and not np.isfinite(values).all():
                            raise ValueError("Joint online Replay contains NaN or Inf.")
                        if key == "episode_id":
                            mapped = np.empty(values.shape, dtype=dtype)
                            for old_id, new_id in source_info[
                                "episode_id_mapping"
                            ].items():
                                mapped[values == old_id] = new_id
                            target[offset : offset + count] = mapped
                            del mapped
                        else:
                            target[offset : offset + count] = values
                        offset += count
                        del values
                        gc.collect()
                    target.flush()
                    if key == "episode_id":
                        _validate_combined_episode_ids(
                            target, episode_count=len(episode_seeds)
                        )
                    _write_npz_array(archive, key, target)
                    memory_map = getattr(target, "_mmap", None)
                    if memory_map is not None:
                        memory_map.close()
                    del target
                    target_path.unlink()
                    gc.collect()
            temporary_replay_path.replace(replay_path)
        finally:
            temporary_replay_path.unlink(missing_ok=True)
    contract_names = (
        "observation_dimension",
        "observation_schema",
        "action_dimension",
        "maximum_icvs",
        "maximum_agents",
        "agent_condition_dimension",
        "plan_embedding_dimension",
        "guidance_dimension",
        "reward_components",
        "reward_semantics",
        "agent_reward_semantics",
        "agent_reward_key",
        "agent_reward_components_key",
        "contains_agent_reward",
        "control_semantics",
        "action_key",
        "action_semantics",
        "posterior_action_semantics",
        "action_alignment",
    )
    manifest = {key: first_manifest[key] for key in contract_names}
    manifest["observation_control_zone_distance_m"] = float(
        first_manifest.get("observation_control_zone_distance_m", 50.0)
    )
    manifest["observation_position_scale_m"] = float(
        first_manifest.get("observation_position_scale_m", 50.0)
    )
    manifest.update(
        {
            "schema_version": ONLINE_REPLAY_CORPUS_SCHEMA,
            "replay_path": str(replay_path),
            "replay_sha256": _sha256(replay_path),
            "transition_count": total_transition_count,
            "episode_count": len(episode_seeds),
            "train_episode_count": train_episode_count,
            "validation_episode_count": validation_episode_count,
            "episode_seeds": episode_seeds,
            "train_seeds": list(train_seed_values),
            "validation_seed": validation_seed_value,
            "validation_rows_used_for_gradient_count": 0,
            "teacher_acceptance_required": False,
            "teacher_policy_source_count": sum(
                count
                for source, count in policy_counts.items()
                if "teacher" in source.lower()
            ),
            "online_environment_collection": True,
            "policy_source_counts": dict(sorted(policy_counts.items())),
            "seed100_access_count": 0,
            "seed73_access_count": 0,
            "current_action_in_source_latent_count": 0,
            "contains_stable_vehicle_ids": True,
            "contains_joint_plan_embedding": True,
            "contains_agent_plan_conditions": True,
            "contains_collision_pair_mask": True,
            "contains_request_mask": True,
            "source_replays": source_records,
            "host_memory_merge_contract": {
                "mode": "one_field_memmap_then_streamed_npz_member",
                "maximum_simultaneous_output_fields": 1,
                "unicode_dtype_compaction": unicode_dtype_audit,
                "output_uncompressed_array_bytes": output_uncompressed_bytes,
            },
            "reward_reweighting": (
                {
                    "applied": True,
                    "target_effective_reward_weights": target_weights.tolist(),
                    "source": "current_online_curriculum_objective",
                }
                if target_weights is not None
                else {"applied": False}
            ),
        }
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _validated_target_reward_weights(
    values: Sequence[float] | None,
) -> np.ndarray | None:
    if values is None:
        return None
    weights = np.asarray(tuple(values), np.float32)
    if weights.shape != (4,) or not np.isfinite(weights).all() or np.any(weights < 0.0):
        raise ValueError("Joint online target reward weights are invalid.")
    return weights


def _npz_array_metadata(
    replay_path: Path,
) -> dict[str, tuple[tuple[int, ...], np.dtype[Any]]]:
    """Read NPY headers from an NPZ without inflating the array payloads."""

    result: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {}
    with zipfile.ZipFile(replay_path) as archive:
        for member in archive.namelist():
            if not member.endswith(".npy"):
                continue
            key = member[:-4]
            with archive.open(member) as handle:
                version = np.lib.format.read_magic(handle)
                if version == (1, 0):
                    shape, _fortran_order, dtype = np.lib.format.read_array_header_1_0(
                        handle
                    )
                elif version == (2, 0):
                    shape, _fortran_order, dtype = np.lib.format.read_array_header_2_0(
                        handle
                    )
                else:
                    shape, _fortran_order, dtype = np.lib.format._read_array_header(
                        handle, version
                    )
            result[key] = (tuple(int(value) for value in shape), np.dtype(dtype))
    return result


def _source_contract(manifest: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        manifest.get("schema_version"),
        manifest.get("observation_schema"),
        manifest.get("observation_dimension"),
        float(manifest.get("observation_control_zone_distance_m", 50.0)),
        float(manifest.get("observation_position_scale_m", 50.0)),
        manifest.get("action_dimension"),
        manifest.get("maximum_icvs"),
        manifest.get("maximum_agents"),
        manifest.get("guidance_dimension"),
        manifest.get("action_key"),
        manifest.get("action_semantics"),
        manifest.get("posterior_action_semantics"),
        manifest.get("reward_semantics"),
        manifest.get("control_semantics"),
        manifest.get("agent_reward_semantics"),
        bool(manifest.get("contains_agent_reward")),
    )


def _validate_contract(contract: tuple[Any, ...], manifest: Mapping[str, Any]) -> None:
    if contract[0] != JOINT_REPLAY_SCHEMA:
        raise ValueError("Joint online Replay schema is incompatible.")
    if contract[1] != JOINT_OBSERVATION_SCHEMA:
        raise ValueError("Joint online Replay observation schema is incompatible.")
    if not all(
        math.isfinite(float(value)) and float(value) > 0.0 for value in contract[3:5]
    ):
        raise ValueError("Joint online Replay observation scales are invalid.")
    if contract[10] != JOINT_ACTION_SEMANTICS:
        raise ValueError("Joint online Replay action semantics are incompatible.")
    if contract[11] != JOINT_POSTERIOR_ACTION_SEMANTICS:
        raise ValueError("Joint online Replay posterior semantics are non-causal.")
    if contract[12] != JOINT_REWARD_SEMANTICS:
        raise ValueError("Joint online Replay reward semantics are incompatible.")
    if contract[13] != JOINT_CONTROL_SEMANTICS:
        raise ValueError("Joint online Replay control semantics are incompatible.")
    if not contract[14] or not contract[15]:
        raise ValueError("Joint online Replay agent reward contract is missing.")
    if int(manifest.get("current_action_in_source_latent_count", -1)) != 0:
        raise ValueError("Joint online Replay contains current-action leakage.")


def _ordered_unique(values: np.ndarray) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for raw in values:
        value = int(raw)
        if value not in seen:
            result.append(value)
            seen.add(value)
    return result


def _validate_episode(
    arrays: Mapping[str, np.ndarray],
    indices: np.ndarray,
    *,
    allowed_seeds: Sequence[int],
) -> None:
    if not len(indices) or np.any(np.diff(indices) != 1):
        raise ValueError("Joint online Replay episode rows must be contiguous.")
    seeds = np.unique(arrays["seed"][indices])
    if len(seeds) != 1 or int(seeds[0]) not in allowed_seeds:
        raise ValueError("Joint online Replay episode seed boundary is invalid.")
    if np.count_nonzero(arrays["is_first"][indices]) != 1 or not bool(
        arrays["is_first"][indices[0]]
    ):
        raise ValueError("Joint online Replay first marker is invalid.")
    if (
        np.count_nonzero(arrays["is_terminal"][indices]) != 1
        or not bool(arrays["is_terminal"][indices[-1]])
        or float(arrays["continuation"][indices[-1]]) != 0.0
    ):
        raise ValueError("Joint online Replay terminal marker is invalid.")
    for values in arrays.values():
        selected = values[indices]
        if selected.dtype.kind == "f" and not np.isfinite(selected).all():
            raise ValueError("Joint online Replay contains NaN or Inf.")


def _validate_combined_episode_ids(
    episode_id_values: np.ndarray, *, episode_count: int
) -> None:
    episode_ids = _ordered_unique(episode_id_values)
    if episode_ids != list(range(episode_count)):
        raise ValueError("Combined Joint online Replay episode IDs are invalid.")
    for episode_id in episode_ids:
        indices = np.flatnonzero(episode_id_values == episode_id)
        if not len(indices) or np.any(np.diff(indices) != 1):
            raise ValueError(
                "Combined Joint online Replay episodes are not contiguous."
            )


def _merged_field_dtype(
    key: str,
    *,
    source_dtype: np.dtype[Any],
    source_infos: Sequence[Mapping[str, Any]],
) -> np.dtype[Any]:
    if source_dtype.kind != "U":
        return source_dtype
    maximum_length = 0
    for source_info in source_infos:
        with np.load(source_info["replay_path"], allow_pickle=False) as source:
            values = np.asarray(source[key])
        maximum_length = max(
            maximum_length,
            int(np.max(np.char.str_len(values), initial=0)),
        )
        del values
        gc.collect()
    return np.dtype(f"U{max(1, maximum_length)}")


def _write_npz_array(
    archive: zipfile.ZipFile,
    key: str,
    values: np.ndarray,
) -> None:
    with archive.open(f"{key}.npy", mode="w", force_zip64=True) as handle:
        np.lib.format.write_array(
            handle,
            np.asanyarray(values),
            allow_pickle=False,
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
