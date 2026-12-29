from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.agents.roadside.v39_replay import (
    V39_COMPATIBLE_PREDECESSOR_OPTION_RETURN_SEMANTICS,
    V39_COMPATIBLE_PREDECESSOR_REPLAY_SCHEMAS,
    V39_COMPATIBLE_PREDECESSOR_REWARD_SEMANTICS,
    V39_MODEL_REWARD_SEMANTICS,
    V39_OPTION_ADVANTAGE_ACTION_DISTANCE_THRESHOLD,
    V39_OPTION_ADVANTAGE_SEMANTICS,
    V39_OPTION_ADVANTAGE_STATE_DISTANCE_MAXIMUM,
    V39_OPTION_ADVANTAGE_TIME_QUANTIZATION_SECONDS,
    V39_OPTION_RETURN_SEMANTICS,
    V39_REPLAY_SCHEMA,
    V39_REWARD_COMPONENTS,
    V39_REWARD_SEMANTICS,
    normalized_discounted_option_returns,
)
from src.control.v39_contract import V39_CONTROL_SEMANTICS


def merge_v39_replays(
    sources: Sequence[tuple[Path, Path]],
    *,
    output_dir: Path,
    train_seeds: Sequence[int],
    validation_seeds: Sequence[int],
) -> dict[str, object]:
    if not sources:
        raise ValueError("v39 Replay merge requires at least one source.")
    train = tuple(int(value) for value in train_seeds)
    validation = tuple(int(value) for value in validation_seeds)
    if not train or not validation or set(train) & set(validation):
        raise ValueError("v39 Replay split seeds are invalid.")
    manifests = [
        json.loads(Path(manifest).read_text(encoding="utf-8"))
        for _replay, manifest in sources
    ]
    reference = manifests[0]
    stable_contract_keys = (
        "control_semantics",
        "action_schema",
        "action_dimension",
        "observation_dimension",
        "cost_dimension",
        "cost_fields",
        "raw_actor_action_is_world_model_input",
        "decoded_semantic_action_is_world_model_input",
        "executed_action_is_actor_target",
        "teacher_target_count",
        "behavior_cloning_loss_enabled",
        "projected_action_nll_enabled",
        "policy_failures_retained",
        "reward_config",
        "post_episode_safety_credit_semantics",
        "option_reward_target_key",
        "option_return_horizon_steps",
        "option_return_discount",
        "option_return_normalized_by_discount_mass",
    )
    compatible_schemas = {
        V39_REPLAY_SCHEMA,
        *V39_COMPATIBLE_PREDECESSOR_REPLAY_SCHEMAS,
    }
    compatible_rewards = {
        V39_REWARD_SEMANTICS,
        *V39_COMPATIBLE_PREDECESSOR_REWARD_SEMANTICS,
    }
    compatible_option_returns = {
        V39_OPTION_RETURN_SEMANTICS,
        *V39_COMPATIBLE_PREDECESSOR_OPTION_RETURN_SEMANTICS,
    }
    for manifest in manifests:
        if (
            manifest.get("schema_version") not in compatible_schemas
            or manifest.get("reward_semantics") not in compatible_rewards
            or manifest.get("option_return_semantics") not in compatible_option_returns
            or manifest.get("control_semantics") != V39_CONTROL_SEMANTICS
        ):
            raise ValueError("v39 Replay source contract is invalid.")
    for manifest in manifests[1:]:
        if any(
            manifest.get(key) != reference.get(key) for key in stable_contract_keys
        ):
            raise ValueError("v39 Replay sources use different contracts.")

    chunks: dict[str, list[np.ndarray]] = {}
    episode_offset = 0
    source_rows: list[dict[str, object]] = []
    observed_seeds: set[int] = set()
    for (replay_path, manifest_path), manifest in zip(
        sources, manifests, strict=True
    ):
        with np.load(replay_path, allow_pickle=False) as archive:
            fields = tuple(archive.files)
            if chunks and set(fields) != set(chunks):
                raise ValueError("v39 Replay sources have different fields.")
            arrays = {key: np.asarray(archive[key]) for key in fields}
        row_count = len(arrays["reward"])
        if row_count <= 0 or any(len(value) != row_count for value in arrays.values()):
            raise ValueError("v39 Replay source row count is invalid.")
        reward_components = np.asarray(arrays["reward_components"], np.float32)
        if reward_components.shape != (row_count, len(V39_REWARD_COMPONENTS)):
            raise ValueError("v39 Replay reward components are invalid.")
        arrays["model_reward"] = reward_components.sum(axis=-1, dtype=np.float32)
        arrays["option_return_target"] = normalized_discounted_option_returns(
            np.asarray(arrays["reward"], np.float32),
            np.asarray(arrays["continuation"], np.float32),
            np.asarray(arrays["episode_id"], np.int32),
            horizon_steps=int(manifest["option_return_horizon_steps"]),
            discount=float(manifest["option_return_discount"]),
        )
        seed_values = set(int(value) for value in np.unique(arrays["seed"]))
        observed_seeds.update(seed_values)
        local_episode = np.asarray(arrays["episode_id"], np.int32)
        unique_episodes = sorted(int(value) for value in np.unique(local_episode))
        remap = {
            old: episode_offset + index for index, old in enumerate(unique_episodes)
        }
        arrays["episode_id"] = np.asarray(
            [remap[int(value)] for value in local_episode], np.int32
        )
        episode_offset += len(unique_episodes)
        for key, value in arrays.items():
            chunks.setdefault(key, []).append(value)
        source_rows.append(
            {
                "replay_path": str(Path(replay_path).resolve()),
                "manifest_path": str(Path(manifest_path).resolve()),
                "replay_sha256": manifest.get("replay_sha256"),
                "transition_count": row_count,
                "seed": manifest.get("seed"),
            }
        )
    expected = set(train) | set(validation)
    unexpected = observed_seeds - expected
    missing = expected - observed_seeds
    if unexpected or missing:
        raise ValueError(
            f"v39 Replay split coverage mismatch; missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}."
        )

    merged = {key: np.concatenate(values, axis=0) for key, values in chunks.items()}
    advantage_fields, advantage_stats = matched_option_advantage_targets(merged)
    merged.update(advantage_fields)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    replay_path = output / "replay.npz"
    np.savez_compressed(replay_path, **merged)
    manifest = {
        **{key: reference.get(key) for key in stable_contract_keys},
        "schema_version": V39_REPLAY_SCHEMA,
        "reward_semantics": V39_REWARD_SEMANTICS,
        "world_model_reward_key": "model_reward",
        "model_reward_semantics": V39_MODEL_REWARD_SEMANTICS,
        "reward_components": list(V39_REWARD_COMPONENTS),
        "reward_config": reference.get("reward_config"),
        "option_return_semantics": V39_OPTION_RETURN_SEMANTICS,
        "action_key": "joint_action",
        "transition_count": int(len(merged["reward"])),
        "episode_count": int(episode_offset),
        "train_seeds": list(train),
        "validation_seed": validation[0] if len(validation) == 1 else None,
        "validation_seeds": list(validation),
        "replay_path": str(replay_path.resolve()),
        "replay_sha256": _sha256(replay_path),
        "post_episode_safety_credit_count": sum(
            int(item.get("post_episode_safety_credit_count", 0))
            for item in manifests
        ),
        "post_episode_option_credit_count": sum(
            int(item.get("post_episode_option_credit_count", 0))
            for item in manifests
        ),
        "post_episode_fallback_credit_count": sum(
            int(item.get("post_episode_fallback_credit_count", 0))
            for item in manifests
        ),
        "corpus_derivation_schema": (
            "v39_dense_dynamics_reward_matched_option_advantage_corpus_v3"
        ),
        "source_reward_contracts_migrated": int(
            sum(
                manifest.get("schema_version") != V39_REPLAY_SCHEMA
                for manifest in manifests
            )
        ),
        "option_advantage_target_key": "option_advantage_target",
        "option_advantage_reference_action_key": "option_reference_action",
        "option_advantage_reference_selected_mask_key": (
            "option_reference_selected_action_mask"
        ),
        "option_advantage_mask_key": "option_advantage_mask",
        "option_advantage_semantics": V39_OPTION_ADVANTAGE_SEMANTICS,
        "option_advantage_action_distance_threshold": (
            V39_OPTION_ADVANTAGE_ACTION_DISTANCE_THRESHOLD
        ),
        "option_advantage_state_distance_maximum": (
            V39_OPTION_ADVANTAGE_STATE_DISTANCE_MAXIMUM
        ),
        # Different random policies continue after the matched decision, so
        # the 64-step contrast is an audit signal, not causal Actor credit.
        "option_advantage_actor_eligible": False,
        "option_advantage_actor_ineligibility_reason": (
            "future_policy_actions_differ_after_matched_intervention"
        ),
        "option_advantage_time_quantization_seconds": (
            V39_OPTION_ADVANTAGE_TIME_QUANTIZATION_SECONDS
        ),
        **advantage_stats,
        "source_count": len(sources),
        "sources": source_rows,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def matched_option_advantage_targets(
    arrays: dict[str, np.ndarray],
    *,
    action_distance_threshold: float = (
        V39_OPTION_ADVANTAGE_ACTION_DISTANCE_THRESHOLD
    ),
    state_distance_maximum: float = V39_OPTION_ADVANTAGE_STATE_DISTANCE_MAXIMUM,
    time_quantization_seconds: float = (
        V39_OPTION_ADVANTAGE_TIME_QUANTIZATION_SECONDS
    ),
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build self-supervised action contrasts from repeated SUMO trajectories.

    Rows are matched only within the same seed, simulation instant, and active
    slot mask. The nearest valid pre-action observation with a materially
    different action becomes the audit reference. The return still includes
    later policy decisions and is therefore not Actor-eligible causal credit.
    """

    required = {
        "joint_action",
        "joint_action_mask",
        "selected_action_mask",
        "option_return_target",
        "seed",
        "simulation_time",
        "observation",
        "observation_mask",
    }
    missing = sorted(required - set(arrays))
    if missing:
        raise ValueError(
            f"v39 matched option advantage is missing fields: {missing}"
        )
    if (
        action_distance_threshold <= 0.0
        or state_distance_maximum <= 0.0
        or time_quantization_seconds <= 0.0
    ):
        raise ValueError("v39 matched option advantage thresholds must be positive.")

    action = np.asarray(arrays["joint_action"], dtype=np.float32)
    action_mask = np.asarray(arrays["joint_action_mask"], dtype=np.float32)
    selected_mask = np.asarray(arrays["selected_action_mask"], dtype=np.float32)
    option_return = np.asarray(arrays["option_return_target"], dtype=np.float32)
    seed = np.asarray(arrays["seed"], dtype=np.int32)
    simulation_time = np.asarray(arrays["simulation_time"], dtype=np.float64)
    observation = np.asarray(arrays["observation"], dtype=np.float32)
    observation_mask = np.asarray(arrays["observation_mask"], dtype=np.float32)
    row_count = len(action)
    if (
        action.ndim != 2
        or action_mask.ndim != 2
        or action.shape[1] != 4 * action_mask.shape[1]
        or selected_mask.shape != action_mask.shape
        or option_return.shape != (row_count,)
        or seed.shape != (row_count,)
        or simulation_time.shape != (row_count,)
        or observation.ndim != 2
        or observation.shape[0] != row_count
        or observation_mask.shape != observation.shape
    ):
        raise ValueError("v39 matched option advantage arrays have invalid shapes.")
    if not all(
        np.isfinite(value).all()
        for value in (
            action,
            action_mask,
            selected_mask,
            option_return,
            simulation_time,
            observation,
            observation_mask,
        )
    ):
        raise ValueError("v39 matched option advantage arrays contain NaN or Inf.")

    reference_action = np.zeros_like(action, dtype=np.float32)
    reference_selected_mask = np.zeros_like(selected_mask, dtype=np.float32)
    advantage_target = np.zeros(row_count, dtype=np.float32)
    advantage_mask = np.zeros(row_count, dtype=np.uint8)
    reference_row = np.full(row_count, -1, dtype=np.int32)
    state_distance = np.zeros(row_count, dtype=np.float32)
    action_distance = np.zeros(row_count, dtype=np.float32)
    quantized_time = np.rint(
        simulation_time / time_quantization_seconds
    ).astype(np.int64)
    groups: dict[tuple[int, int, bytes], list[int]] = {}
    active_rows = np.flatnonzero(action_mask.sum(axis=-1) > 0.5)
    for row in active_rows:
        groups.setdefault(
            (
                int(seed[row]),
                int(quantized_time[row]),
                action_mask[row].tobytes(),
            ),
            [],
        ).append(int(row))

    for rows in groups.values():
        if len(rows) < 2:
            continue
        candidates = np.asarray(rows, dtype=np.int64)
        active_fields = np.repeat(action_mask[candidates[0]] > 0.5, 4)
        if not np.any(active_fields):
            continue
        group_action = action[candidates][:, active_fields]
        for row in candidates:
            differences = np.mean(
                np.abs(action[row, active_fields][None, :] - group_action), axis=-1
            )
            candidate_positions = np.flatnonzero(
                differences > action_distance_threshold
            )
            if not len(candidate_positions):
                continue
            candidate_rows = candidates[candidate_positions]
            common_valid = (
                (observation_mask[row] > 0.5)[None, :]
                & (observation_mask[candidate_rows] > 0.5)
            )
            valid_count = common_valid.sum(axis=-1)
            distance_sum = (
                np.abs(observation[row][None, :] - observation[candidate_rows])
                * common_valid
            ).sum(axis=-1)
            distances = np.where(
                valid_count > 0,
                distance_sum / np.maximum(valid_count, 1),
                np.inf,
            )
            eligible_positions = np.flatnonzero(
                np.isfinite(distances) & (distances <= state_distance_maximum)
            )
            if not len(eligible_positions):
                continue
            candidate_positions = candidate_positions[eligible_positions]
            candidate_rows = candidate_rows[eligible_positions]
            distances = distances[eligible_positions]
            # np.lexsort is deterministic: state similarity is primary, then
            # prefer the larger action contrast and finally the lower row id.
            order = np.lexsort(
                (
                    candidate_rows,
                    -differences[candidate_positions],
                    distances,
                )
            )
            selected_order = int(order[0])
            selected_position = int(candidate_positions[selected_order])
            selected_row = int(candidates[selected_position])
            reference_action[row] = action[selected_row]
            reference_selected_mask[row] = selected_mask[selected_row]
            advantage_target[row] = option_return[row] - option_return[selected_row]
            advantage_mask[row] = 1
            reference_row[row] = selected_row
            state_distance[row] = float(distances[selected_order])
            action_distance[row] = float(differences[selected_position])

    paired_rows = advantage_mask.astype(bool)
    paired_count = int(paired_rows.sum())
    active_count = int(len(active_rows))
    split_counts = {
        str(int(value)): int(np.sum(paired_rows & (seed == value)))
        for value in np.unique(seed)
    }
    stats: dict[str, object] = {
        "option_advantage_active_row_count": active_count,
        "option_advantage_pair_count": paired_count,
        "option_advantage_coverage": (
            float(paired_count / active_count) if active_count else 0.0
        ),
        "option_advantage_nontrivial_target_count": int(
            np.sum(np.abs(advantage_target[paired_rows]) > 0.01)
        ),
        "option_advantage_pair_count_by_seed": split_counts,
        "option_advantage_target_absolute_mean": (
            float(np.mean(np.abs(advantage_target[paired_rows])))
            if paired_count
            else 0.0
        ),
        "option_advantage_state_distance_mean": (
            float(np.mean(state_distance[paired_rows])) if paired_count else 0.0
        ),
        "option_advantage_state_distance_maximum": (
            float(np.max(state_distance[paired_rows])) if paired_count else 0.0
        ),
        "option_advantage_state_distance_rejection_threshold": float(
            state_distance_maximum
        ),
        "option_advantage_action_distance_mean": (
            float(np.mean(action_distance[paired_rows])) if paired_count else 0.0
        ),
    }
    fields = {
        "option_reference_action": reference_action,
        "option_reference_selected_action_mask": reference_selected_mask,
        "option_advantage_target": advantage_target,
        "option_advantage_mask": advantage_mask,
        "option_advantage_reference_row": reference_row,
        "option_advantage_state_distance": state_distance,
        "option_advantage_action_distance": action_distance,
    }
    return fields, stats


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
