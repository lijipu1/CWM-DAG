from __future__ import annotations

import hashlib
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.agents.roadside.replay_builder import build_roadside_replay
from src.training.reservation_curriculum_dataset import RESERVATION_ORDERINGS


RESERVATION_ACTOR_REPLAY_SCHEMA = "roadside_reservation_actor_replay_v1"
RESERVATION_CANDIDATE_IDS = tuple(
    f"reservation_{ordering}" for ordering in RESERVATION_ORDERINGS
)


def build_combined_reservation_phase_replay(
    *,
    corpus_root: Path,
    phase_library_path: Path,
    output_dir: Path,
    orderings: Sequence[str] = RESERVATION_ORDERINGS,
) -> dict[str, Any]:
    """Build a phase-prior RSSM context replay from all reservation orderings."""

    corpus_root = Path(corpus_root)
    output_dir = Path(output_dir)
    corpus_audit = json.loads(
        (corpus_root / "corpus_training_audit.json").read_text(encoding="utf-8")
    )
    if not corpus_audit.get("approved_for_reservation_policy_training"):
        raise RuntimeError("Reservation corpus is not approved for policy training.")
    intermediate = output_dir / "per_ordering"
    sources: list[tuple[str, dict[str, Any], dict[str, np.ndarray]]] = []
    for ordering in tuple(str(value) for value in orderings):
        if ordering not in RESERVATION_ORDERINGS:
            raise ValueError(f"Unknown reservation ordering: {ordering}")
        manifest = build_roadside_replay(
            scenarios_dir=corpus_root / ordering,
            phase_library_path=phase_library_path,
            output_dir=intermediate / ordering,
            allow_reservation_phase_prior=True,
        )
        with np.load(manifest["replay_path"], allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        sources.append((ordering, manifest, arrays))
    if not sources:
        raise ValueError("At least one reservation ordering is required.")
    reference = sources[0][1]
    for _ordering, manifest, _arrays in sources[1:]:
        for key in ("phase_ids", "observation_fields", "action_dimension"):
            if manifest[key] != reference[key]:
                raise ValueError("Per-ordering phase replay schemas differ.")

    combined: dict[str, list[np.ndarray]] = {
        key: [] for key in sources[0][2]
    }
    scenarios: list[dict[str, Any]] = []
    source_hashes: dict[str, dict[str, str]] = {}
    episode_offset = 0
    for ordering, manifest, arrays in sources:
        local_episode = np.asarray(arrays["episode_id"], np.int32)
        remapped_episode = local_episode + episode_offset
        for key, value in arrays.items():
            combined[key].append(
                remapped_episode if key == "episode_id" else np.asarray(value)
            )
        for item in manifest["scenarios"]:
            scenarios.append(
                {
                    **item,
                    "episode_id": int(item["episode_id"]) + episode_offset,
                    "scenario": f"{ordering}/{item['scenario']}",
                    "reservation_ordering": ordering,
                }
            )
        for scenario, hashes in manifest["source_hashes"].items():
            source_hashes[f"{ordering}/{scenario}"] = hashes
        episode_offset += int(len(manifest["scenarios"]))
    arrays = {key: np.concatenate(values, axis=0) for key, values in combined.items()}
    if np.any(arrays["seed"] == 100):
        raise RuntimeError("seed100 entered combined reservation replay.")
    if len(np.unique(arrays["episode_id"])) != episode_offset:
        raise ValueError("Combined reservation episode IDs are not unique.")
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_path = output_dir / "roadside_replay_v1.npz"
    np.savez_compressed(replay_path, **arrays)
    manifest = {
        **{
            key: reference[key]
            for key in (
                "schema_version",
                "phase_library_sha256",
                "phase_count",
                "phase_ids",
                "observation_dimension",
                "observation_fields",
                "action_dimension",
                "reward_components",
                "train_seeds",
                "validation_seed",
            )
        },
        "replay_path": str(replay_path.resolve()),
        "replay_sha256": _sha256(replay_path),
        "transition_count": int(len(arrays["reward"])),
        "train_transition_count": int(
            np.isin(arrays["seed"], (7, 13, 21)).sum()
        ),
        "validation_transition_count": int((arrays["seed"] == 42).sum()),
        "seed100_access_count": 0,
        "cross_episode_sequence_count": 0,
        "selected_infeasible_action_count": int(
            np.sum(
                arrays["phase_action"] * (1.0 - arrays["phase_action_mask"])
            )
        ),
        "minimum_hold_mask_extension_count": int(
            np.sum(arrays["phase_action_mask"] - arrays["phase_candidate_mask"])
        ),
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
        "source_hashes": source_hashes,
        "reservation_orderings": list(orderings),
        "corpus_training_audit_sha256": _sha256(
            corpus_root / "corpus_training_audit.json"
        ),
        "data_semantics": {
            "source": "reservation_curriculum_corpus_v1",
            "control_observation_schema": (
                "hierarchical_control_observation_v3_stopline_distance_50m"
            ),
            "control_zone_distance_m": 50.0,
            "roadside_interval_seconds": 0.2,
            "selected_phase_is_behavior_action": True,
            "selected_phase_is_reservation_prior_context": True,
            "reservation_plan_is_primary_control_action": True,
            "reservation_plan_is_logged_separately": True,
            "seed100_access_count": 0,
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def build_reservation_actor_replay(
    *,
    corpus_root: Path,
    phase_replay_v2_dir: Path,
    latent_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    corpus_audit = json.loads(
        (Path(corpus_root) / "corpus_training_audit.json").read_text(
            encoding="utf-8"
        )
    )
    if not corpus_audit.get("approved_for_reservation_policy_training"):
        raise RuntimeError("Reservation corpus is not approved for Actor training.")
    phase_replay_v2_dir = Path(phase_replay_v2_dir)
    latent_dir = Path(latent_dir)
    replay_manifest = json.loads(
        (phase_replay_v2_dir / "manifest.json").read_text(encoding="utf-8")
    )
    latent_manifest = json.loads(
        (latent_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if replay_manifest.get("schema_version") != "roadside_replay_v2":
        raise ValueError("Reservation Actor requires causal phase Replay V2.")
    if (
        latent_manifest.get("schema_version")
        != "roadside_source_posterior_latent_v2"
        or latent_manifest.get("replay_sha256") != replay_manifest.get("replay_sha256")
        or latent_manifest.get("posterior_action_semantics")
        != "previous_phase_action_t_minus_1"
    ):
        raise ValueError("Reservation latent and phase Replay V2 contracts differ.")
    replay_path = _resolve_payload(
        replay_manifest,
        "replay_path",
        phase_replay_v2_dir,
        "roadside_replay_v2.npz",
    )
    latent_path = _resolve_payload(
        latent_manifest,
        "latent_path",
        latent_dir,
        "roadside_source_posterior_latent_v2.npz",
    )
    with np.load(replay_path, allow_pickle=False) as archive:
        replay = {key: np.asarray(archive[key]) for key in archive.files}
    with np.load(latent_path, allow_pickle=False) as archive:
        latent = np.asarray(archive["latent"], np.float32)
        latent_episode = np.asarray(archive["episode_id"], np.int32)
        latent_time = np.asarray(archive["simulation_time"], np.float32)
        latent_seed = np.asarray(archive["seed"], np.int32)
        latent_scenario = np.asarray(archive["scenario_id"]).astype(str)
    if not (
        np.array_equal(latent_episode, replay["episode_id"])
        and np.allclose(latent_time, replay["simulation_time"], atol=1.0e-6)
        and np.array_equal(latent_seed, replay["seed"])
        and np.array_equal(latent_scenario, replay["scenario_id"].astype(str))
    ):
        raise ValueError("Reservation latent rows do not align with phase replay.")
    decision_cache: dict[str, dict[int, dict[str, str]]] = {}
    rows: dict[str, list[Any]] = {
        key: []
        for key in (
            "latent",
            "candidate_features",
            "action_mask",
            "selected_action",
            "reward",
            "reward_components",
            "plan_return",
            "continuation",
            "seed",
            "episode_id",
            "scenario_id",
            "simulation_time",
            "traffic_level",
            "icv_penetration",
            "phase_action",
        )
    }
    selected_missing_count = 0
    plan_returns = _n_step_returns(
        replay["reward"], replay["continuation"], replay["episode_id"],
        horizon=25, discount=0.99,
    )
    for index in range(len(replay["reward"])):
        scenario_id = str(replay["scenario_id"][index])
        decisions = decision_cache.get(scenario_id)
        if decisions is None:
            decision_path = Path(corpus_root) / scenario_id / "phase_decisions.csv"
            if not decision_path.is_file():
                raise FileNotFoundError(f"Missing reservation decisions: {decision_path}")
            decisions = {
                _time_key(item["simulation_time"]): item
                for item in _read_csv(decision_path)
            }
            decision_cache[scenario_id] = decisions
        decision = decisions.get(_time_key(replay["simulation_time"][index]))
        if decision is None:
            raise ValueError(
                f"No reservation decision for {scenario_id} at {replay['simulation_time'][index]}"
            )
        selected_id = str(decision.get("selected_reservation_candidate_id", ""))
        if not selected_id:
            continue
        feature_map = json.loads(decision["reservation_candidate_features"] or "{}")
        mask_map = json.loads(decision["reservation_candidate_mask"] or "{}")
        features = np.zeros((len(RESERVATION_CANDIDATE_IDS), 16), np.float32)
        mask = np.zeros(len(RESERVATION_CANDIDATE_IDS), np.float32)
        selected = np.zeros(len(RESERVATION_CANDIDATE_IDS), np.float32)
        for slot, candidate_id in enumerate(RESERVATION_CANDIDATE_IDS):
            if candidate_id in feature_map:
                value = np.asarray(feature_map[candidate_id], np.float32)
                if value.shape != (16,) or not np.isfinite(value).all():
                    raise ValueError("Reservation candidate feature row is invalid.")
                features[slot] = value
            mask[slot] = float(bool(mask_map.get(candidate_id, False)))
        if selected_id not in RESERVATION_CANDIDATE_IDS:
            selected_missing_count += 1
            continue
        selected[RESERVATION_CANDIDATE_IDS.index(selected_id)] = 1.0
        if np.any(selected * (1.0 - mask)):
            raise ValueError("Selected reservation plan is not hard-feasible.")
        values = {
            "latent": latent[index],
            "candidate_features": features,
            "action_mask": mask,
            "selected_action": selected,
            "reward": replay["reward"][index],
            "reward_components": replay["reward_components"][index],
            "plan_return": plan_returns[index],
            "continuation": replay["continuation"][index],
            "seed": replay["seed"][index],
            "episode_id": replay["episode_id"][index],
            "scenario_id": scenario_id,
            "simulation_time": replay["simulation_time"][index],
            "traffic_level": replay["traffic_level"][index],
            "icv_penetration": replay["icv_penetration"][index],
            "phase_action": replay["phase_action"][index],
        }
        for key, value in values.items():
            rows[key].append(value)
    arrays = {
        "latent": np.asarray(rows["latent"], np.float32),
        "candidate_features": np.asarray(rows["candidate_features"], np.float32),
        "action_mask": np.asarray(rows["action_mask"], np.float32),
        "selected_action": np.asarray(rows["selected_action"], np.float32),
        "reward": np.asarray(rows["reward"], np.float32),
        "reward_components": np.asarray(rows["reward_components"], np.float32),
        "plan_return": np.asarray(rows["plan_return"], np.float32),
        "continuation": np.asarray(rows["continuation"], np.float32),
        "seed": np.asarray(rows["seed"], np.int32),
        "episode_id": np.asarray(rows["episode_id"], np.int32),
        "scenario_id": np.asarray(rows["scenario_id"], dtype="U96"),
        "simulation_time": np.asarray(rows["simulation_time"], np.float32),
        "traffic_level": np.asarray(rows["traffic_level"], np.int8),
        "icv_penetration": np.asarray(rows["icv_penetration"], np.float32),
        "phase_action": np.asarray(rows["phase_action"], np.float32),
    }
    if not len(arrays["reward"]):
        raise RuntimeError("No executed reservation plans were found.")
    if np.any(arrays["seed"] == 100) or selected_missing_count:
        raise RuntimeError("Reservation replay violated its seed or action boundary.")
    if np.any(arrays["action_mask"].sum(-1) == 0) or np.any(
        arrays["selected_action"] * (1.0 - arrays["action_mask"])
    ):
        raise RuntimeError("Reservation replay contains an illegal action mask.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_output = output_dir / "reservation_actor_replay_v1.npz"
    np.savez_compressed(replay_output, **arrays)
    manifest = {
        "schema_version": RESERVATION_ACTOR_REPLAY_SCHEMA,
        "replay_path": str(replay_output.resolve()),
        "replay_sha256": _sha256(replay_output),
        "phase_replay_sha256": replay_manifest["replay_sha256"],
        "latent_sha256": latent_manifest["latent_sha256"],
        "world_model_checkpoint_sha256": latent_manifest[
            "world_model_checkpoint_sha256"
        ],
        "world_model_training_replay_sha256": latent_manifest.get(
            "world_model_training_replay_sha256"
        ),
        "world_model_compatible_replay_transfer": bool(
            latent_manifest.get("compatible_replay_transfer", False)
        ),
        "world_model_compatible_replay_transfer_checks": latent_manifest.get(
            "compatible_replay_transfer_checks", {}
        ),
        "posterior_action_semantics": "previous_phase_action_t_minus_1",
        "current_reservation_action_in_source_latent_count": 0,
        "candidate_ids": list(RESERVATION_CANDIDATE_IDS),
        "candidate_feature_schema": "reservation_plan_features_v1_16d",
        "return_semantics": "25_step_5_second_discounted_phase_reward",
        "return_discount": 0.99,
        "sample_count": int(len(arrays["reward"])),
        "train_sample_count": int(np.isin(arrays["seed"], (7, 13, 21)).sum()),
        "validation_sample_count": int((arrays["seed"] == 42).sum()),
        "train_seeds": [7, 13, 21],
        "validation_seed": 42,
        "seed100_access_count": 0,
        "selected_infeasible_action_count": 0,
        "corpus_training_audit_sha256": _sha256(
            Path(corpus_root) / "corpus_training_audit.json"
        ),
        "selected_action_counts": {
            candidate_id: int(arrays["selected_action"][:, index].sum())
            for index, candidate_id in enumerate(RESERVATION_CANDIDATE_IDS)
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_payload(
    manifest: dict[str, Any], key: str, parent: Path, default_name: str
) -> Path:
    candidates: list[Path] = []
    if manifest.get(key):
        path = Path(str(manifest[key]))
        candidates.extend((path, Path.cwd() / path, parent / path.name))
    candidates.append(parent / default_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve {key}: {candidates}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _time_key(value: str | float | np.floating[Any]) -> int:
    return int(round(float(value) * 1000.0))


def _n_step_returns(
    reward: np.ndarray,
    continuation: np.ndarray,
    episode_id: np.ndarray,
    *,
    horizon: int,
    discount: float,
) -> np.ndarray:
    result = np.zeros(len(reward), np.float32)
    for index in range(len(reward)):
        total = 0.0
        weight = 1.0
        episode = episode_id[index]
        for future in range(index, min(index + horizon, len(reward))):
            if episode_id[future] != episode:
                break
            total += weight * float(reward[future])
            if not bool(continuation[future]):
                break
            weight *= discount
        result[index] = total
    return result
