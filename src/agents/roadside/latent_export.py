from __future__ import annotations

from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import pickle
import sys
from typing import Any
import zipfile

import numpy as np

from src.agents.roadside.v26_replay import (
    V26_EXECUTION_DYNAMICS_CONTRACT,
    V26_REPLAY_SCHEMA,
)
from src.traffic.joint_seed_contract import validate_audited_joint_seed

from .world_model import (
    CHECKPOINT_SCHEMA,
    RoadsideWorldModelConfig,
    make_official_roadside_world_model,
)


LATENT_SCHEMA = "roadside_posterior_latent_v1"
LATENT_SCHEMA_V2 = "roadside_source_posterior_latent_v2"
LATENT_SCHEMA_JOINT = "roadside_joint_source_posterior_latent_v1"
LATENT_SCHEMA_JOINT_RUNTIME = "roadside_joint_runtime_source_posterior_latent_v1"
LATENT_SCHEMA_V26 = "roadside_v26_source_posterior_latent_v1"
JOINT_REPLAY_SCHEMA = "roadside_joint_replay_v1_causal"
JOINT_POSTERIOR_ACTION_SEMANTICS = "previous_joint_action_t_minus_1"


def export_roadside_posterior_latents(
    *,
    replay_path: Path,
    replay_manifest_path: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    allow_compatible_replay_transfer: bool = False,
    allow_unapproved_development_checkpoint: bool = False,
    runtime_equivalent: bool = False,
) -> dict[str, Any]:
    """Export reviewed latents or explicitly isolated development latents."""

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_manifest = json.loads(
        (checkpoint_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if checkpoint_manifest.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Roadside world-model checkpoint schema is incompatible.")
    checkpoint_approved = bool(
        checkpoint_manifest.get("approved_for_downstream", False)
    )
    if not checkpoint_approved and not allow_unapproved_development_checkpoint:
        raise RuntimeError(
            "Roadside world-model checkpoint is not approved for downstream latent export."
        )
    checkpoint_path = checkpoint_dir / "checkpoint.pkl"
    checkpoint_hash = _sha256(checkpoint_path)
    if checkpoint_hash != checkpoint_manifest.get("checkpoint_sha256"):
        raise ValueError("Roadside world-model checkpoint hash mismatch.")
    with checkpoint_path.open("rb") as handle:
        checkpoint = pickle.load(handle)
    replay_manifest = json.loads(Path(replay_manifest_path).read_text(encoding="utf-8"))
    replay_hash_matches = checkpoint.get("replay_sha256") == replay_manifest.get(
        "replay_sha256"
    )
    export_contract = _posterior_export_contract(replay_manifest)
    if runtime_equivalent and (
        replay_manifest.get("schema_version")
        not in {JOINT_REPLAY_SCHEMA, V26_REPLAY_SCHEMA}
        or not bool(export_contract["causal"])
    ):
        raise ValueError(
            "Runtime-equivalent posterior export requires causal Joint Replay."
        )
    transfer_checks = {
        "explicit_transfer_enabled": bool(allow_compatible_replay_transfer),
        "causal_replay": bool(export_contract["causal"]),
        "observation_dimension_matches": int(
            replay_manifest.get("observation_dimension", -1)
        )
        == int(checkpoint["config"]["observation_dimension"]),
        "action_dimension_matches": int(replay_manifest.get("action_dimension", -1))
        == int(checkpoint["config"]["action_dimension"]),
        "action_key_matches": str(replay_manifest.get("action_key", "phase_action"))
        == str(checkpoint["config"].get("action_key", "phase_action")),
        "source_action_alignment_matches": bool(export_contract["alignment_valid"]),
        "seed100_access_zero": int(replay_manifest.get("seed100_access_count", -1))
        == 0,
    }
    compatible_transfer = not replay_hash_matches and all(transfer_checks.values())
    if not replay_hash_matches and not compatible_transfer:
        raise ValueError(
            "Roadside checkpoint and Replay hashes differ without an explicit "
            "compatible causal-transfer contract."
        )
    observation_key = str(export_contract["observation_key"])
    observation_mask_key = str(export_contract["observation_mask_key"])
    posterior_action_key = str(export_contract["posterior_action_key"])
    posterior_fields = tuple(
        dict.fromkeys(
            (
                "episode_id",
                "simulation_time",
                "seed",
                "is_first",
                observation_key,
                observation_mask_key,
                posterior_action_key,
            )
        )
    )
    arrays, posterior_loaded_bytes = _load_npz_fields(
        replay_path,
        posterior_fields,
        artifact_name="Roadside posterior Replay",
    )
    if np.any(arrays["seed"] == 100):
        raise RuntimeError("seed100 entered Roadside posterior export.")

    import elements
    import jax
    import jax.numpy as jnp
    import ninjax as nj

    project_root = Path(__file__).resolve().parents[3]
    dreamer_root = project_root / "third_party" / "dreamerv3"
    if str(dreamer_root) not in sys.path:
        sys.path.insert(0, str(dreamer_root))
    import embodied
    import embodied.jax.nets as dreamer_nets
    from dreamerv3 import rssm

    dreamer_nets.COMPUTE_DTYPE = jnp.float32
    config = RoadsideWorldModelConfig(**checkpoint["config"])
    model = make_official_roadside_world_model(
        config, elements=elements, embodied=embodied, rssm=rssm, jnp=jnp
    )
    params = jax.tree.map(jnp.asarray, checkpoint["params"])
    if export_contract["causal"] and not export_contract["alignment_valid"]:
        raise RuntimeError("Roadside source latent action alignment is invalid.")
    required = {observation_key, observation_mask_key, posterior_action_key}
    missing = sorted(required - set(arrays))
    if missing:
        raise ValueError(f"Roadside Replay is missing posterior fields: {missing}")
    latent = np.empty(
        (
            len(arrays["episode_id"]),
            config.deterministic_state_dimension
            + config.stochastic_state_dimension * config.stochastic_classes,
        ),
        dtype=np.float32,
    )
    if runtime_equivalent:
        from src.control.runtime_backends import _OfficialRSSMUpdater

        updater = _OfficialRSSMUpdater(
            kind="roadside",
            checkpoint_dir=checkpoint_dir,
            allow_unapproved_development_checkpoint=(
                allow_unapproved_development_checkpoint
            ),
        )
        latent = _runtime_equivalent_latents(
            arrays=arrays,
            updater=updater,
            observation_key=observation_key,
            observation_mask_key=observation_mask_key,
            posterior_action_key=posterior_action_key,
            latent_dimension=latent.shape[-1],
        )
    else:
        episode_ids = np.unique(arrays["episode_id"])
        for episode_id in episode_ids:
            indices = np.flatnonzero(arrays["episode_id"] == episode_id)
            if not len(indices) or np.any(np.diff(indices) != 1):
                raise RuntimeError("Roadside Replay episode rows must be contiguous.")
            seed_values = np.unique(arrays["seed"][indices])
            if len(seed_values) != 1:
                raise RuntimeError(
                    "Roadside Replay episode has an invalid seed boundary."
                )
            validate_audited_joint_seed(int(seed_values[0]))
            batch = {
                "target_value": jnp.asarray(arrays[observation_key][indices][None]),
                "target_mask": jnp.asarray(arrays[observation_mask_key][indices][None]),
                "action_vector": jnp.asarray(
                    arrays[posterior_action_key][indices][None]
                ),
                "is_first": jnp.asarray(arrays["is_first"][indices][None]),
            }
            _, (features, _entries) = nj.pure(model.posterior)(
                params, batch, False, seed=10_000 + int(episode_id)
            )
            latent[indices] = np.asarray(jax.device_get(features[0]), dtype=np.float32)
    if not np.all(np.isfinite(latent)):
        raise RuntimeError("Roadside posterior export produced NaN or Inf.")

    identity_arrays = {
        "episode_id": arrays["episode_id"],
        "simulation_time": arrays["simulation_time"],
        "seed": arrays["seed"],
    }
    del arrays
    gc.collect()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latent_filename = (
        "roadside_joint_runtime_source_posterior_latent_v1.npz"
        if runtime_equivalent
        else str(export_contract["latent_filename"])
    )
    latent_path = output_dir / latent_filename
    replay_v2 = replay_manifest.get("schema_version") == "roadside_replay_v2"
    replay_schema = replay_manifest.get("schema_version")
    joint_replay = replay_schema in {JOINT_REPLAY_SCHEMA, V26_REPLAY_SCHEMA}
    payload_fields: tuple[str, ...] = ()
    if replay_v2:
        payload_fields = (
            "scenario_id",
            "source_row_index",
            "phase_action",
            "phase_action_mask",
        )
    elif joint_replay:
        payload_fields = (
            "scenario_id",
            "joint_action",
            "joint_action_mask",
            "source_icv_slot_ids",
            "source_hdv_slot_ids",
        )
        if replay_schema == JOINT_REPLAY_SCHEMA:
            payload_fields = (*payload_fields, "guidance", "policy_source")
    sample_count = int(len(latent))
    latent_dimension = int(latent.shape[-1])
    payload_audit = _write_streamed_latent_npz(
        path=latent_path,
        latent=latent,
        identity_arrays=identity_arrays,
        replay_path=replay_path,
        payload_fields=payload_fields,
        joint_replay=joint_replay,
    )
    source_seeds = sorted(int(value) for value in np.unique(identity_arrays["seed"]))
    source_validation_seed = replay_manifest.get("validation_seed")
    source_train_seeds = replay_manifest.get("train_seeds")
    if source_train_seeds is None:
        source_train_seeds = [
            seed for seed in source_seeds if seed != source_validation_seed
        ]
    manifest = {
        "schema_version": (
            LATENT_SCHEMA_JOINT_RUNTIME
            if runtime_equivalent
            else str(export_contract["latent_schema"])
        ),
        "latent_path": str(latent_path),
        "latent_sha256": _sha256(latent_path),
        "latent_dimension": latent_dimension,
        "sample_count": sample_count,
        "source_seeds": source_seeds,
        "train_seeds": [int(seed) for seed in source_train_seeds],
        "validation_seed": (
            int(source_validation_seed) if source_validation_seed is not None else None
        ),
        "seed100_access_count": 0,
        "world_model_checkpoint_sha256": checkpoint_hash,
        "world_model_config": asdict(config),
        "replay_sha256": replay_manifest["replay_sha256"],
        "world_model_training_replay_sha256": checkpoint.get("replay_sha256"),
        "compatible_replay_transfer": compatible_transfer,
        "compatible_replay_transfer_checks": transfer_checks,
        "gradient_update_count": 0,
        "sumo_access_count": 0,
        "runtime_equivalent_streaming_posterior": bool(runtime_equivalent),
        "posterior_execution_mode": (
            "online_single_step_carry_seed_0"
            if runtime_equivalent
            else "offline_full_sequence_seed_by_episode"
        ),
        "posterior_action_semantics": (
            str(export_contract["posterior_action_semantics"])
        ),
        "current_action_in_source_latent_count": (
            0 if export_contract["causal"] else None
        ),
        "action_key": str(replay_manifest.get("action_key", "phase_action")),
        "action_semantics": replay_manifest.get("action_semantics"),
        "contains_stable_vehicle_ids": bool(joint_replay),
        "contains_joint_action_mask": bool(joint_replay),
        "contains_request_mask": bool(payload_audit["source_contains_request_mask"]),
        "contains_vlm_guidance": bool(joint_replay),
        "host_memory_loading_contract": {
            "mode": "posterior_then_streamed_payload_fields",
            "posterior_fields": list(posterior_fields),
            "posterior_loaded_array_bytes": posterior_loaded_bytes,
            **payload_audit,
            "posterior_tensors_released_before_payload_load": True,
        },
        "source_checkpoint_approved_for_downstream": checkpoint_approved,
        "unapproved_development_checkpoint_explicitly_allowed": bool(
            allow_unapproved_development_checkpoint and not checkpoint_approved
        ),
        "development_only": not checkpoint_approved,
        "approved_for_online_control": False,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _runtime_equivalent_latents(
    *,
    arrays: dict[str, np.ndarray],
    updater: Any,
    observation_key: str,
    observation_mask_key: str,
    posterior_action_key: str,
    latent_dimension: int,
) -> np.ndarray:
    """Replay the exact online single-step posterior state machine."""

    latent = np.empty((len(arrays["episode_id"]), latent_dimension), np.float32)
    previous_episode_id: int | None = None
    completed_episode_ids: set[int] = set()
    for index in range(len(latent)):
        episode_id = int(arrays["episode_id"][index])
        first = bool(arrays["is_first"][index])
        episode_changed = (
            previous_episode_id is None or episode_id != previous_episode_id
        )
        if episode_changed:
            if episode_id in completed_episode_ids:
                raise RuntimeError(
                    "Runtime posterior Replay episodes must be contiguous."
                )
            if not first:
                raise RuntimeError(
                    "Runtime posterior episode does not start with is_first."
                )
            if previous_episode_id is not None:
                completed_episode_ids.add(previous_episode_id)
            validate_audited_joint_seed(int(arrays["seed"][index]))
            updater.reset()
            previous_episode_id = episode_id
        elif first:
            raise RuntimeError(
                "Runtime posterior episode has an unexpected internal reset."
            )
        value = updater.step(
            arrays[observation_key][index],
            arrays[observation_mask_key][index],
            arrays[posterior_action_key][index],
            is_first=first,
        )
        value = np.asarray(value, np.float32).reshape(-1)
        if value.shape != (latent_dimension,) or not np.isfinite(value).all():
            raise RuntimeError("Runtime posterior updater emitted an invalid latent.")
        latent[index] = value
    return latent


def _posterior_export_contract(replay_manifest: dict[str, Any]) -> dict[str, Any]:
    schema = replay_manifest.get("schema_version")
    alignment = replay_manifest.get("action_alignment", {}).get("source_latent")
    if schema == JOINT_REPLAY_SCHEMA:
        semantics = replay_manifest.get("posterior_action_semantics")
        valid = bool(
            replay_manifest.get("action_key") == "joint_action"
            and semantics == JOINT_POSTERIOR_ACTION_SEMANTICS
            and alignment == "posterior(observation_t, previous_joint_action_t_minus_1)"
            and int(replay_manifest.get("current_action_in_source_latent_count", -1))
            == 0
        )
        return {
            "causal": True,
            "alignment_valid": valid,
            "observation_key": "source_observation",
            "observation_mask_key": "source_observation_mask",
            "posterior_action_key": "previous_joint_action",
            "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
            "latent_schema": LATENT_SCHEMA_JOINT,
            "latent_filename": "roadside_joint_source_posterior_latent_v1.npz",
        }
    if schema == V26_REPLAY_SCHEMA:
        semantics = replay_manifest.get("posterior_action_semantics")
        valid = bool(
            replay_manifest.get("action_key") == "joint_action"
            and semantics == JOINT_POSTERIOR_ACTION_SEMANTICS
            and alignment == "posterior(observation_t, previous_joint_action_t_minus_1)"
            and int(replay_manifest.get("current_action_in_source_latent_count", -1))
            == 0
            and bool(replay_manifest.get("contains_diffusion_training_fields"))
            and replay_manifest.get("execution_dynamics_contract")
            == V26_EXECUTION_DYNAMICS_CONTRACT
        )
        return {
            "causal": True,
            "alignment_valid": valid,
            "observation_key": "source_observation",
            "observation_mask_key": "source_observation_mask",
            "posterior_action_key": "previous_joint_action",
            "posterior_action_semantics": JOINT_POSTERIOR_ACTION_SEMANTICS,
            "latent_schema": LATENT_SCHEMA_V26,
            "latent_filename": "roadside_v26_source_posterior_latent_v1.npz",
        }
    if schema == "roadside_replay_v2":
        valid = bool(
            alignment == "posterior(observation_t, previous_phase_action_t_minus_1)"
            and int(replay_manifest.get("current_action_in_source_latent_count", -1))
            == 0
        )
        return {
            "causal": True,
            "alignment_valid": valid,
            "observation_key": "source_observation",
            "observation_mask_key": "source_observation_mask",
            "posterior_action_key": "previous_phase_action",
            "posterior_action_semantics": "previous_phase_action_t_minus_1",
            "latent_schema": LATENT_SCHEMA_V2,
            "latent_filename": "roadside_source_posterior_latent_v2.npz",
        }
    return {
        "causal": False,
        "alignment_valid": False,
        "observation_key": "observation",
        "observation_mask_key": "observation_mask",
        "posterior_action_key": "phase_action",
        "posterior_action_semantics": "legacy_phase_action_same_row",
        "latent_schema": LATENT_SCHEMA,
        "latent_filename": "roadside_posterior_latent_v1.npz",
    }


def _load_npz_fields(
    path: Path,
    fields: tuple[str, ...],
    *,
    optional_fields: tuple[str, ...] = (),
    artifact_name: str,
) -> tuple[dict[str, np.ndarray], int]:
    """Load an explicit NPZ field set without materializing audit-only tensors."""

    with np.load(path, allow_pickle=False) as source:
        missing = sorted(set(fields) - set(source.files))
        if missing:
            raise ValueError(f"{artifact_name} is missing required fields: {missing}")
        selected = (*fields, *(key for key in optional_fields if key in source.files))
        arrays = {key: np.asarray(source[key]) for key in selected}
    return arrays, int(sum(array.nbytes for array in arrays.values()))


def _compact_unicode_array(array: np.ndarray) -> np.ndarray:
    """Preserve string values while removing unused fixed-width padding."""

    value = np.asarray(array)
    if value.dtype.kind != "U" or value.size == 0:
        return value
    maximum_length = int(np.max(np.char.str_len(value), initial=0))
    return value.astype(f"U{max(1, maximum_length)}", copy=False)


def _write_streamed_latent_npz(
    *,
    path: Path,
    latent: np.ndarray,
    identity_arrays: dict[str, np.ndarray],
    replay_path: Path,
    payload_fields: tuple[str, ...],
    joint_replay: bool,
) -> dict[str, Any]:
    """Write a standard compressed NPZ while holding one Replay field at a time."""

    temporary = path.with_name(f"{path.name}.tmp")
    loaded_bytes = 0
    compacted_bytes = 0
    dtype_before: dict[str, str] = {}
    dtype_after: dict[str, str] = {}
    output_fields = list(payload_fields)
    try:
        with np.load(replay_path, allow_pickle=False) as source:
            missing = sorted(set(payload_fields) - set(source.files))
            if missing:
                raise ValueError(
                    "Roadside latent payload Replay is missing required fields: "
                    f"{missing}"
                )
            source_contains_request_mask = "request_mask" in source.files
            source_fields = [(key, key) for key in payload_fields]
            if joint_replay:
                request_source = (
                    "request_mask"
                    if source_contains_request_mask
                    else "joint_action_mask"
                )
                source_fields.append(("request_mask", request_source))
                output_fields.extend(("source_row_index", "request_mask"))

            with zipfile.ZipFile(
                temporary,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                allowZip64=True,
            ) as archive:
                _write_npz_array(archive, "latent", latent)
                for key, value in identity_arrays.items():
                    _write_npz_array(archive, key, value)
                if joint_replay:
                    _write_npz_array(
                        archive,
                        "source_row_index",
                        np.arange(len(latent), dtype=np.int64),
                    )
                for output_key, source_key in source_fields:
                    raw = np.asarray(source[source_key])
                    loaded_bytes += int(raw.nbytes)
                    dtype_before[output_key] = str(raw.dtype)
                    compact = _compact_unicode_array(raw)
                    compacted_bytes += int(compact.nbytes)
                    dtype_after[output_key] = str(compact.dtype)
                    _write_npz_array(archive, output_key, compact)
                    del compact, raw
                    gc.collect()
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return {
        "payload_fields": output_fields,
        "payload_loaded_array_bytes": loaded_bytes,
        "payload_compacted_array_bytes": compacted_bytes,
        "payload_dtype_before": dtype_before,
        "payload_dtype_after": dtype_after,
        "payload_write_mode": "zipfile_streamed_npy_members",
        "maximum_simultaneous_replay_payload_fields": 1,
        "source_contains_request_mask": source_contains_request_mask,
    }


def _write_npz_array(
    archive: zipfile.ZipFile,
    key: str,
    value: np.ndarray,
) -> None:
    with archive.open(f"{key}.npy", mode="w", force_zip64=True) as handle:
        np.lib.format.write_array(
            handle,
            np.asanyarray(value),
            allow_pickle=False,
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
