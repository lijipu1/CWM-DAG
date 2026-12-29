from __future__ import annotations

import csv
import hashlib
import json
import pickle
from pathlib import Path
import sys
from typing import Any

import numpy as np
import yaml

from .actor_critic_single_batch import latent_dim_from_config
from .world_model_full_offline import (
    SEGMENTS_PATH,
    load_or_build_train_validation_dataset,
)
from .world_model_single_batch import (
    DREAMER_ROOT,
    PROJECT_ROOT,
    _make_vehicle_world_model,
    load_checkpoint,
    numpy_batch,
)
from .world_model_small_subset import slice_batch


SCHEMA_VERSION = "vehicle_roadside_joint_source_latent_v1"


def build_joint_latent_context(
    *,
    vehicle_config_path: Path,
    vehicle_world_model_checkpoint: Path,
    roadside_replay_dir: Path,
    roadside_latent_dir: Path,
    output_dir: Path,
    batch_size: int = 64,
    maximum_context_age_seconds: float = 1.0,
) -> dict[str, Any]:
    if batch_size <= 0 or maximum_context_age_seconds <= 0.0:
        raise ValueError("Joint latent dimensions must be positive.")
    config = yaml.safe_load(Path(vehicle_config_path).read_text(encoding="utf-8"))
    dataset = load_or_build_train_validation_dataset(config)
    windows = dataset["windows"]
    count = len(windows)
    if not count:
        raise ValueError("Vehicle train/validation dataset has no windows.")

    replay_manifest = _read_json(Path(roadside_replay_dir) / "manifest.json")
    latent_manifest = _read_json(Path(roadside_latent_dir) / "manifest.json")
    if not (
        replay_manifest.get("schema_version") == "roadside_replay_v2"
        and latent_manifest.get("schema_version")
        == "roadside_source_posterior_latent_v2"
        and latent_manifest.get("replay_sha256") == replay_manifest.get("replay_sha256")
        and latent_manifest.get("posterior_action_semantics")
        == "previous_phase_action_t_minus_1"
        and int(latent_manifest.get("current_action_in_source_latent_count", -1)) == 0
    ):
        raise ValueError("Joint latent construction requires causal Roadside V2 artifacts.")
    replay_path = _resolve_payload(
        replay_manifest, "replay_path", Path(roadside_replay_dir), "roadside_replay_v2.npz"
    )
    latent_path = _resolve_payload(
        latent_manifest,
        "latent_path",
        Path(roadside_latent_dir),
        "roadside_source_posterior_latent_v2.npz",
    )
    with np.load(replay_path, allow_pickle=False) as archive:
        road_scenario = archive["scenario_id"].astype(str)
        road_time = np.asarray(archive["simulation_time"], np.float64)
        road_seed = np.asarray(archive["seed"], np.int32)
        current_phase = np.asarray(archive["previous_phase_action"], np.float32)
        candidate_phase = np.asarray(archive["phase_candidate_mask"], np.float32)
        traffic_risk = np.asarray(archive["source_observation"][:, :104], np.float32)
        traffic_risk_mask = np.asarray(
            archive["source_observation_mask"][:, :104], np.float32
        )
    with np.load(latent_path, allow_pickle=False) as archive:
        road_latent = np.asarray(archive["latent"], np.float32)
        if not np.array_equal(archive["scenario_id"].astype(str), road_scenario) or not np.allclose(
            archive["simulation_time"], road_time, atol=1e-6
        ):
            raise ValueError("Roadside replay/latent row alignment failed.")

    segment_start = _segment_start_times(SEGMENTS_PATH)
    vehicle_time = np.zeros(count, np.float64)
    aligned_road_row = np.full(count, -1, np.int64)
    scenario_id = np.empty(count, dtype=f"<U{max(len(row['scenario_id']) for row in windows)}")
    split = np.empty(count, dtype="<U10")
    seed = np.zeros(count, np.int32)
    road_rows_by_scenario = {
        scenario: np.flatnonzero(road_scenario == scenario)
        for scenario in np.unique(road_scenario)
    }
    for index, window in enumerate(windows):
        scenario = str(window["scenario_id"])
        if "seed100" in scenario or window["split"] == "heldout_test":
            raise RuntimeError("seed100 entered joint latent construction.")
        key = str(window["segment_id"])
        if key not in segment_start:
            raise ValueError(f"Missing Vehicle segment start time: {key}")
        # The D6/D7 latent start is posterior(target_observation, executed_action).
        timestamp = segment_start[key] + (int(window["start_index"]) + 1) * 0.2
        road_rows = road_rows_by_scenario.get(scenario)
        if road_rows is None or not len(road_rows):
            raise ValueError(f"Roadside context has no matching scenario: {scenario}")
        position = int(np.searchsorted(road_time[road_rows], timestamp + 1e-8, side="right") - 1)
        if position < 0:
            raise ValueError(f"No causal Roadside context before Vehicle time: {scenario} {timestamp}")
        road_row = int(road_rows[position])
        age = timestamp - float(road_time[road_row])
        if age < -1e-6 or age > maximum_context_age_seconds + 1e-6:
            raise ValueError(f"Roadside context age is invalid: {scenario} age={age}")
        if int(road_seed[road_row]) == 100:
            raise RuntimeError("seed100 Roadside context entered joint latent construction.")
        vehicle_time[index] = timestamp
        aligned_road_row[index] = road_row
        scenario_id[index] = scenario
        split[index] = str(window["split"])
        seed[index] = int(scenario.rsplit("seed", 1)[1])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "window_index.npy", np.arange(count, dtype=np.int32), allow_pickle=False)
    np.save(output_dir / "scenario_id.npy", scenario_id, allow_pickle=False)
    np.save(output_dir / "split.npy", split, allow_pickle=False)
    np.save(output_dir / "seed.npy", seed, allow_pickle=False)
    np.save(output_dir / "vehicle_latent_time.npy", vehicle_time.astype(np.float32), allow_pickle=False)
    np.save(
        output_dir / "roadside_latent_time.npy",
        road_time[aligned_road_row].astype(np.float32),
        allow_pickle=False,
    )
    context_age = (vehicle_time - road_time[aligned_road_row]).astype(np.float32)
    np.save(output_dir / "context_age.npy", context_age, allow_pickle=False)
    np.save(output_dir / "roadside_source_row.npy", aligned_road_row, allow_pickle=False)
    np.save(output_dir / "roadside_latent.npy", road_latent[aligned_road_row], allow_pickle=False)
    np.save(output_dir / "current_phase_target.npy", current_phase[aligned_road_row], allow_pickle=False)
    np.save(output_dir / "candidate_phase_target.npy", candidate_phase[aligned_road_row], allow_pickle=False)
    np.save(output_dir / "traffic_risk_target.npy", traffic_risk[aligned_road_row], allow_pickle=False)
    np.save(
        output_dir / "traffic_risk_target_mask.npy",
        traffic_risk_mask[aligned_road_row],
        allow_pickle=False,
    )
    _export_vehicle_latents(
        config=config,
        dataset=dataset,
        checkpoint_dir=Path(vehicle_world_model_checkpoint),
        output_path=output_dir / "vehicle_latent.npy",
        batch_size=batch_size,
    )
    content_files = tuple(sorted(path.name for path in output_dir.glob("*.npy")))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "sample_count": count,
        "train_sample_count": int((split == "train").sum()),
        "validation_sample_count": int((split == "validation").sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "vehicle_latent_dimension": latent_dim_from_config(config),
        "roadside_latent_dimension": int(road_latent.shape[-1]),
        "roadside_context_dimension": 128,
        "maximum_context_age_seconds": maximum_context_age_seconds,
        "maximum_observed_context_age_seconds": float(context_age.max()),
        "minimum_observed_context_age_seconds": float(context_age.min()),
        "future_context_alignment_count": int((context_age < -1e-6).sum()),
        "cross_scenario_alignment_count": int(
            sum(road_scenario[row] != scenario for row, scenario in zip(aligned_road_row, scenario_id))
        ),
        "posterior_semantics": {
            "vehicle": "posterior(target_observation_t_plus_1, executed_action_t)",
            "roadside": "posterior(observation_r, previous_phase_action_r_minus_1)",
            "alignment": "latest_same_scenario_roadside_time_not_after_vehicle_posterior_time",
        },
        "context_supervision": {
            "current_phase_dimension": int(current_phase.shape[-1]),
            "candidate_phase_dimension": int(candidate_phase.shape[-1]),
            "traffic_risk_dimension": int(traffic_risk.shape[-1]),
        },
        "vehicle_world_model_checkpoint_sha256": _sha256(
            Path(vehicle_world_model_checkpoint) / "checkpoint.pkl"
        ),
        "roadside_world_model_checkpoint_sha256": latent_manifest[
            "world_model_checkpoint_sha256"
        ],
        "roadside_replay_sha256": replay_manifest["replay_sha256"],
        "roadside_latent_sha256": latent_manifest["latent_sha256"],
        "content_files": list(content_files),
        "dataset_sha256": _directory_hash(output_dir, content_files),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _export_vehicle_latents(
    *,
    config: dict[str, Any],
    dataset: dict[str, Any],
    checkpoint_dir: Path,
    output_path: Path,
    batch_size: int,
) -> None:
    import elements  # type: ignore
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    import ninjax as nj  # type: ignore

    if str(DREAMER_ROOT) not in sys.path:
        sys.path.insert(0, str(DREAMER_ROOT))
    import embodied  # type: ignore
    import embodied.jax.nets as dreamer_nets  # type: ignore
    from dreamerv3 import rssm  # type: ignore

    if jax.default_backend() != "gpu":
        raise RuntimeError("Formal joint latent export requires JAX GPU.")
    if not config["training"].get("mixed_precision", False):
        dreamer_nets.COMPUTE_DTYPE = jnp.float32
    model = _make_vehicle_world_model(config, elements, embodied, rssm, jnp)
    np_all = numpy_batch(dataset["batch"], np)
    initialize = slice_batch(np_all, [0], np)
    _ = nj.init(model.loss)({}, jax.tree.map(jnp.asarray, initialize), True, seed=7)
    params = jax.tree.map(jnp.asarray, load_checkpoint(checkpoint_dir)["params"])

    def posterior_start(data: dict[str, Any]) -> Any:
        reset = data["is_first"][:, :1]
        observation = {
            "value": data["target_value"][:, :1],
            "valid_mask": data["target_mask"][:, :1],
        }
        action = {"vehicle_action": data["action_vector"][:, :1]}
        size = reset.shape[0]
        enc_carry = model.enc.initial(size)
        dyn_carry = model.dyn.initial(size)
        enc_carry, _, tokens = model.enc(enc_carry, observation, reset, False)
        dyn_carry, _, _ = model.dyn.observe(dyn_carry, tokens, action, reset, False)
        return model.feat2tensor(dyn_carry)

    dimension = latent_dim_from_config(config)
    destination = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.float32, shape=(len(dataset["windows"]), dimension)
    )
    for offset in range(0, len(dataset["windows"]), batch_size):
        indices = list(range(offset, min(offset + batch_size, len(dataset["windows"]))))
        data = jax.tree.map(jnp.asarray, slice_batch(np_all, indices, np))
        _, latent = nj.pure(posterior_start)(params, data, seed=7 + offset)
        values = np.asarray(jax.device_get(latent), np.float32).reshape(len(indices), -1)
        if values.shape[-1] != dimension or not np.isfinite(values).all():
            raise RuntimeError("Vehicle posterior latent export produced an invalid tensor.")
        destination[offset : offset + len(indices)] = values
    destination.flush()


def _segment_start_times(path: Path) -> dict[str, float]:
    result: dict[str, float] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            result[str(row["segment_id"])] = float(row["start_time"])
    return result


def _resolve_payload(
    manifest: dict[str, Any], key: str, parent: Path, default_name: str
) -> Path:
    value = manifest.get(key)
    candidates: list[Path] = []
    if value:
        path = Path(str(value))
        candidates.extend((path, PROJECT_ROOT / path, parent / path.name))
    candidates.append(parent / default_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {key}: {candidates}")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_hash(directory: Path, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        with (directory / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
