from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .diffusion_jax import DiffusionTrainingBatch, JAXDiffusionConfig


TRAIN_SEEDS = frozenset({7, 13, 21})
VALIDATION_SEED = 42
FORBIDDEN_SEED = 100
JOINT_DEVELOPMENT_SEED_CONTRACT = "explicit_train_validation_blind_seeds_v1"
REQUIRED_ARRAYS = frozenset(
    {"trajectory", "rssm_latent", "phase_embedding", "agent_mask", "seed"}
)
CAUSAL_SCHEMA = "roadside_diffusion_dataset_v3_causal"
RESERVATION_CAUSAL_SCHEMA = "roadside_reservation_diffusion_dataset_v1_causal"
RESERVATION_AGENT_CONDITION_SCHEMA = (
    "roadside_reservation_diffusion_dataset_v2_agent_condition_causal"
)
RESERVATION_RELATIVE_TRAJECTORY_SCHEMA = (
    "roadside_reservation_diffusion_dataset_v3_relative_trajectory_causal"
)
JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA = (
    "roadside_joint_plan_diffusion_dataset_v1_relative_trajectory_causal"
)
JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA = (
    "roadside_joint_plan_residual_diffusion_dataset_v1_causal"
)
JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA = (
    "roadside_joint_plan_residual_diffusion_dataset_v2_standardized_causal"
)
JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA = (
    "roadside_joint_plan_residual_diffusion_dataset_v3_state_only_standardized_causal"
)


@dataclass(frozen=True)
class DiffusionDataset:
    trajectory: np.ndarray
    rssm_latent: np.ndarray
    phase_embedding: np.ndarray
    agent_mask: np.ndarray
    trajectory_mask: np.ndarray
    agent_condition: np.ndarray
    seed: np.ndarray
    source_sha256: str
    metadata: Mapping[str, Any]
    sample_origin: np.ndarray | None = None
    counterfactual_group_id: np.ndarray | None = None

    @property
    def training_seeds(self) -> tuple[int, ...]:
        configured = self.metadata.get("train_seeds")
        return (
            tuple(int(value) for value in configured)
            if configured is not None
            else tuple(sorted(TRAIN_SEEDS))
        )

    @property
    def validation_seeds(self) -> tuple[int, ...]:
        configured = self.metadata.get("validation_seeds")
        if configured is not None:
            return tuple(int(value) for value in configured)
        return (int(self.metadata.get("validation_seed", VALIDATION_SEED)),)

    @property
    def train_indices(self) -> np.ndarray:
        return np.flatnonzero(np.isin(self.seed, self.training_seeds))

    @property
    def validation_indices(self) -> np.ndarray:
        return np.flatnonzero(np.isin(self.seed, self.validation_seeds))

    def batch(self, indices: Iterable[int]) -> DiffusionTrainingBatch:
        selected = np.asarray(tuple(indices), dtype=np.int64)
        if selected.ndim != 1 or not len(selected):
            raise ValueError("Diffusion batch indices must be a non-empty vector.")
        return DiffusionTrainingBatch(
            self.trajectory[selected],
            np.concatenate(
                [self.rssm_latent[selected], self.phase_embedding[selected]], axis=-1
            ),
            self.agent_mask[selected],
            self.trajectory_mask[selected],
            self.agent_condition[selected],
            (
                None
                if self.counterfactual_group_id is None
                else _counterfactual_pair_index(self.counterfactual_group_id[selected])
            ),
        )

    def audit(self) -> dict[str, Any]:
        unique, counts = np.unique(self.seed, return_counts=True)
        return {
            "source_sha256": self.source_sha256,
            "sample_count": int(len(self.seed)),
            "seed_counts": {
                str(int(seed)): int(count) for seed, count in zip(unique, counts)
            },
            "train_sample_count": int(len(self.train_indices)),
            "validation_sample_count": int(len(self.validation_indices)),
            "seed100_access_count": 0,
            "training_seeds": list(self.training_seeds),
            "validation_seeds": list(self.validation_seeds),
            "validation_seed": (
                self.validation_seeds[0] if len(self.validation_seeds) == 1 else None
            ),
            "trajectory_shape": list(self.trajectory.shape),
            "rssm_latent_shape": list(self.rssm_latent.shape),
            "phase_embedding_shape": list(self.phase_embedding.shape),
            "condition_dimension": int(
                self.rssm_latent.shape[-1] + self.phase_embedding.shape[-1]
            ),
            "agent_mask_shape": list(self.agent_mask.shape),
            "trajectory_mask_shape": list(self.trajectory_mask.shape),
            "agent_condition_shape": list(self.agent_condition.shape),
            "label_semantics": self.metadata.get(
                "label_semantics", "unspecified_test_fixture"
            ),
            "approved_for_candidate_phase_risk_training": bool(
                self.metadata.get("approved_for_candidate_phase_risk_training", False)
                or self.metadata.get(
                    "approved_for_reservation_plan_risk_training", False
                )
                or self.metadata.get(
                    "approved_for_joint_plan_trajectory_training", False
                )
                or self.metadata.get("approved_for_joint_plan_residual_training", False)
            ),
            "control_plan_condition_schema": self.metadata.get(
                "control_plan_condition_schema", "candidate_phase_embedding"
            ),
            "contains_counterfactual_sample_origin": self.sample_origin is not None,
            "counterfactual_sample_count": int(
                np.count_nonzero(self.sample_origin == 1)
                if self.sample_origin is not None
                else 0
            ),
            "contains_counterfactual_group_id": (
                self.counterfactual_group_id is not None
            ),
        }


def load_diffusion_dataset(path: Path, config: JAXDiffusionConfig) -> DiffusionDataset:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        schema_version = manifest.get("schema_version")
        if schema_version not in {
            "roadside_diffusion_dataset_v1",
            "roadside_diffusion_dataset_v2",
            CAUSAL_SCHEMA,
            RESERVATION_CAUSAL_SCHEMA,
            RESERVATION_AGENT_CONDITION_SCHEMA,
            RESERVATION_RELATIVE_TRAJECTORY_SCHEMA,
            JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
            JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA,
            JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
            JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
        }:
            raise ValueError("Unsupported Diffusion dataset directory schema.")
        if schema_version in {
            CAUSAL_SCHEMA,
            RESERVATION_CAUSAL_SCHEMA,
            RESERVATION_AGENT_CONDITION_SCHEMA,
            RESERVATION_RELATIVE_TRAJECTORY_SCHEMA,
        }:
            if (
                not manifest.get("causal_source_latent")
                or manifest.get("posterior_action_semantics")
                != "previous_phase_action_t_minus_1"
                or int(
                    manifest.get(
                        "current_action_in_source_latent_count",
                        manifest.get(
                            "current_reservation_action_in_source_latent_count",
                            -1,
                        ),
                    )
                )
                != 0
            ):
                raise ValueError("Causal Diffusion dataset integrity gate failed.")
        if schema_version in {
            JOINT_PLAN_RELATIVE_TRAJECTORY_SCHEMA,
            JOINT_PLAN_RESIDUAL_TRAJECTORY_SCHEMA,
            JOINT_PLAN_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
            JOINT_STATE_ONLY_STANDARDIZED_RESIDUAL_TRAJECTORY_SCHEMA,
        } and (
            not manifest.get("causal_source_latent")
            or manifest.get("posterior_action_semantics")
            != "previous_joint_action_t_minus_1"
            or int(manifest.get("current_joint_action_in_source_latent_count", -1)) != 0
        ):
            raise ValueError("Causal Joint Diffusion dataset integrity gate failed.")
        payload_keys = REQUIRED_ARRAYS | {"trajectory_mask"}
        if config.agent_condition_dimension:
            payload_keys |= {"agent_condition"}
        if "sample_origin.npy" in manifest.get("content_files", ()):
            payload_keys |= {"sample_origin"}
        if "counterfactual_group_id.npy" in manifest.get("content_files", ()):
            payload_keys |= {"counterfactual_group_id"}
        payload = {
            key: np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            for key in payload_keys
        }
        content_files = tuple(
            str(value)
            for value in manifest.get(
                "content_files", tuple(f"{key}.npy" for key in sorted(payload))
            )
        )
        source_sha256 = _directory_hash(path, content_files)
        metadata = manifest
    else:
        archive = np.load(path, allow_pickle=False)
        missing = REQUIRED_ARRAYS - set(archive.files)
        if missing:
            archive.close()
            raise ValueError(f"Diffusion dataset is missing arrays: {sorted(missing)}")
        payload = {key: archive[key] for key in archive.files}
        source_sha256 = _sha256(path)
        metadata = {"schema_version": "unit_test_or_legacy_npz"}
    trajectory = np.asarray(payload["trajectory"], dtype=np.float32)
    rssm_latent = np.asarray(payload["rssm_latent"], dtype=np.float32)
    phase_embedding = np.asarray(payload["phase_embedding"], dtype=np.float32)
    agent_mask = np.asarray(payload["agent_mask"], dtype=np.float32)
    trajectory_mask = np.asarray(
        payload.get("trajectory_mask", agent_mask[:, None, :]), dtype=np.float32
    )
    agent_condition = np.asarray(
        payload.get(
            "agent_condition",
            np.zeros((trajectory.shape[0], config.maximum_agents, 0), np.float32),
        ),
        dtype=np.float32,
    )
    seeds = np.asarray(payload["seed"], dtype=np.int32).reshape(-1)
    sample_origin = (
        np.asarray(payload["sample_origin"], dtype=np.uint8).reshape(-1)
        if "sample_origin" in payload
        else None
    )
    counterfactual_group_id = (
        np.asarray(payload["counterfactual_group_id"]).astype("U256").reshape(-1)
        if "counterfactual_group_id" in payload
        else None
    )
    if not path.is_dir():
        archive.close()
    sample_count = trajectory.shape[0]
    if rssm_latent.ndim != 2 or phase_embedding.ndim != 2:
        raise ValueError("rssm_latent and phase_embedding must be rank-2 arrays.")
    expected_trajectory = (
        sample_count,
        config.horizon,
        config.maximum_agents,
        config.trajectory_dimensions,
    )
    if trajectory.shape != expected_trajectory:
        raise ValueError(
            f"trajectory shape {trajectory.shape} does not match {expected_trajectory}."
        )
    if rssm_latent.shape[0] != sample_count or phase_embedding.shape[0] != sample_count:
        raise ValueError(
            "RSSM latent or phase embedding sample count does not match trajectory."
        )
    if rssm_latent.shape[-1] + phase_embedding.shape[-1] != config.condition_dimension:
        raise ValueError(
            "RSSM latent plus phase embedding does not match condition_dimension."
        )
    if agent_mask.shape != (sample_count, config.maximum_agents):
        raise ValueError("agent_mask shape does not match maximum_agents.")
    if trajectory_mask.shape == (sample_count, 1, config.maximum_agents):
        trajectory_mask = np.broadcast_to(
            trajectory_mask, (sample_count, config.horizon, config.maximum_agents)
        ).copy()
    if trajectory_mask.shape != (sample_count, config.horizon, config.maximum_agents):
        raise ValueError(
            "trajectory_mask shape does not match horizon and maximum_agents."
        )
    expected_agent_condition = (
        sample_count,
        config.maximum_agents,
        config.agent_condition_dimension,
    )
    if agent_condition.shape != expected_agent_condition:
        raise ValueError(
            "agent_condition shape does not match maximum_agents and configuration."
        )
    if seeds.shape != (sample_count,):
        raise ValueError("seed length does not match sample count.")
    if sample_origin is not None and (
        sample_origin.shape != (sample_count,)
        or not np.all((sample_origin == 0) | (sample_origin == 1))
    ):
        raise ValueError("sample_origin must be a binary vector per sample.")
    if counterfactual_group_id is not None and counterfactual_group_id.shape != (
        sample_count,
    ):
        raise ValueError("counterfactual_group_id must contain one ID per sample.")
    if np.any(seeds == FORBIDDEN_SEED):
        raise RuntimeError("seed100 is forbidden in the development Diffusion dataset.")
    explicit_development_contract = (
        metadata.get("development_seed_contract") == JOINT_DEVELOPMENT_SEED_CONTRACT
    )
    allowed_seeds = (
        {
            int(value)
            for key in ("train_seeds", "validation_seeds", "blind_test_seeds")
            for value in metadata.get(key, ())
        }
        if explicit_development_contract
        else set(TRAIN_SEEDS) | {VALIDATION_SEED}
    )
    if explicit_development_contract:
        split_sets = tuple(
            {int(value) for value in metadata.get(key, ())}
            for key in ("train_seeds", "validation_seeds", "blind_test_seeds")
        )
        if (
            not split_sets[0]
            or not split_sets[1]
            or any(
                left & right
                for index, left in enumerate(split_sets)
                for right in split_sets[index + 1 :]
            )
            or FORBIDDEN_SEED in allowed_seeds
            or allowed_seeds != {int(value) for value in np.unique(seeds)}
            or not bool(metadata.get("development_only"))
        ):
            raise ValueError("Explicit Joint development seed contract is invalid.")
    unexpected = set(int(value) for value in np.unique(seeds)) - allowed_seeds
    if unexpected:
        raise ValueError(f"Unexpected dataset seeds: {sorted(unexpected)}")
    if (
        not np.all(np.isfinite(trajectory))
        or not np.all(np.isfinite(rssm_latent))
        or not np.all(np.isfinite(phase_embedding))
        or not np.all(np.isfinite(agent_condition))
    ):
        raise ValueError("Diffusion dataset contains NaN or Inf.")
    if not np.all((agent_mask == 0.0) | (agent_mask == 1.0)) or not np.all(
        (trajectory_mask == 0.0) | (trajectory_mask == 1.0)
    ):
        raise ValueError("agent masks must be binary.")
    if np.any(trajectory_mask > agent_mask[:, None, :]):
        raise ValueError("trajectory_mask cannot activate a currently inactive agent.")
    dataset = DiffusionDataset(
        trajectory,
        rssm_latent,
        phase_embedding,
        agent_mask,
        trajectory_mask,
        agent_condition,
        seeds,
        source_sha256,
        metadata,
        sample_origin,
        counterfactual_group_id,
    )
    if not len(dataset.train_indices) or not len(dataset.validation_indices):
        raise ValueError("Both training and validation samples are required.")
    return dataset


def _counterfactual_pair_index(group_ids: np.ndarray) -> np.ndarray:
    result = np.full(len(group_ids), -1, np.int32)
    positions: dict[str, list[int]] = {}
    for index, value in enumerate(group_ids):
        group_id = str(value)
        if group_id:
            positions.setdefault(group_id, []).append(index)
    for members in positions.values():
        for offset in range(0, len(members) - 1, 2):
            left, right = members[offset : offset + 2]
            result[left] = right
            result[right] = left
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _directory_hash(directory: Path, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name in names:
        path = directory / name
        digest.update(name.encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
